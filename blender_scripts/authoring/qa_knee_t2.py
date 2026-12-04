"""GATE-T2 combined knee review pack (m1a-r6 anatomy-v2, PROPOSED).

The K1 lesson is baked in: this gate shows the knee NEUTRAL AND BENT
in one pack. Everything rendered here is PROPOSED/evaluation state —
canonical production-base data stays r4 and untouched; all weights are
EPHEMERAL r6-plate evaluations, regenerated at promotion (K2 pattern).

Two stages (one file so the data contract cannot drift):

  1. HOST (Python 3.12 — the byte-authoritative interpreter):
       python blender_scripts/authoring/qa_knee_t2.py prepare [--out DIR]
     Builds the r6 topology + the three anatomy-v2 candidates, their
     ephemeral r6-plate weights and skeleton fits, the 9-angle frozen-
     threshold metric table (+ thickness-basin regression vs the
     rejected r4/R2 knee), pivot-drift and protected-region proofs;
     writes t2-summary.json, REVIEW.md and _internal/t2-payload.json.

  2. RENDER (pinned Blender, headless):
       blender --background --factory-startup --python \
           blender_scripts/authoring/qa_knee_t2.py -- render [--out DIR]
     Reads the payload (no cross-interpreter regeneration of anything
     numeric) and renders the pack: neutral set, full bend strip for
     the recommended candidate, matched-camera OLD-vs-NEW comparisons,
     bent wireframe proofs, weight/anatomy heat diagnostics, and the
     intensity alternates.

Default output: builds/_review/m1a-r6-t2-knee-anatomy/
"""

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
    base_data,
    deform_checks,
    knee_anatomy,
    knee_topology,
    skeleton_fit,
    weights3,
)

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "m1a-r6-t2-knee-anatomy"
CANDIDATES = ("subtle", "balanced", "pronounced")
RECOMMENDED = "pronounced"
# bend strip: knee flexion + a natural hip raise per station
ANGLES = ((0, 0.0), (15, 10.0), (30, 18.0), (45, 25.0), (60, 30.0),
          (75, 35.0), (90, 40.0), (110, 48.0), (130, 55.0))
WIRE_COLOR = (0.05, 0.9, 0.25, 1.0)


def knee_pose(angle: float, hip: float) -> dict:
    return {"UpperLeg.L": {"axis": (-1.0, 0.0, 0.0), "angle_deg": hip},
            "LowerLeg.L": {"axis": (1.0, 0.0, 0.0), "angle_deg": float(angle)}}


def parse_out(argv: list[str]) -> Path:
    out = DEFAULT_OUT
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    resolved = out.resolve()
    canonical = (base_data.PRODUCTION_BASE_DIR).resolve()
    if canonical == resolved or canonical in resolved.parents \
            or resolved in canonical.parents:
        raise SystemExit("refusing to write a review pack into canonical data")
    return resolved


# ====================================================================
# stage 1: HOST prepare
# ====================================================================

def prepare(out: Path) -> None:
    # since the m1a-r6 promotion the canonical body already contains
    # the loops + anatomy; the T2 evaluation chain starts from the
    # archived m1a-r4 ingestion stage
    base = base_data.load_base_body(base_data.R4_STAGE_DIR)
    lm = base_data.load_landmarks()
    sym = base_data.load_symmetry_map(base_data.R4_STAGE_DIR)
    overrides = weights3.load_overrides()
    canon_weights = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weights.json").read_text()
    )["weights"]

    r6, partner = knee_topology.insert_knee_loops(base, sym)
    sym_ext = knee_topology.extended_symmetry(sym, partner)
    n_orig = len(base["verts"])

    def screen(mesh, weights, layout):
        verts = [tuple(v) for v in mesh["verts"]]
        faces = [tuple(f) for f in mesh["faces"]]
        edges = deform_checks.edge_list(faces)
        th = deform_checks.THRESHOLDS
        table = {}
        ok = True
        for angle, hip in ANGLES:
            mats = deform_checks.pose_bone_matrices(layout, knee_pose(angle, hip))
            d = deform_checks.skin_vertices(verts, weights, mats)
            m = deform_checks.deformation_metrics(verts, d, faces, edges)
            basin = deform_checks.knee_silhouette_basin(verts, d, faces, layout)
            table[str(angle)] = {
                "basin_mm": round(basin["max_basin_m"] * 1000, 1),
                "max_edge_stretch": round(m["max_edge_stretch"], 3),
                "min_edge_compression": round(m["min_edge_compression"], 3),
                "min_face_area_ratio": round(m["min_face_area_ratio"], 3),
            }
            if (m["max_edge_stretch"] >= th["max_edge_stretch"]["fail"]
                    or m["min_edge_compression"] <= th["min_edge_compression"]["fail"]
                    or m["min_face_area_ratio"] <= th["min_face_area_ratio"]["fail"]):
                ok = False
        table["frozen_thresholds_pass"] = ok
        return table

    old_layout = skeleton_fit.fit_skeleton(base, lm)
    summary = {
        "asset": "GATE-T2 knee anatomy-v2 evaluation (PROPOSED, ephemeral)",
        "topology_revision": knee_topology.PROPOSED_REVISION,
        "anatomy_version": knee_anatomy.ANATOMY_V2_VERSION,
        "knee_profile": "r6-plate",
        "recommended_candidate": RECOMMENDED,
        "canonical_status": "canonical remains m1a-r4; nothing here is promoted",
        "baseline_old_r4_r2": screen(base, canon_weights, old_layout),
        "candidates": {},
    }

    payload = {
        "note": "EPHEMERAL render payload — host-generated, NOT canonical",
        "old_layout": old_layout,
        "candidates": {},
    }

    for name in CANDIDATES:
        cand = knee_anatomy.candidate_v2(r6, partner, name)
        res = weights3.generate(cand, lm, sym_ext, overrides,
                                knee_profile="r6-plate")
        battery = weights3.validate_weights(cand, sym_ext, res["weights_doc"])
        fails = [c["name"] for c in battery if not c["ok"]]
        if fails:
            raise SystemExit(f"weights battery failed for {name}: {fails}")
        weights = res["weights_doc"]["weights"]
        layout = res["layout"]
        pivot = layout["bones"]["LowerLeg.L"]["head"]
        meas = knee_anatomy.knee_measurements(cand, lm)
        # protected regions: original-vertex weight diffs vs canonical
        prov = res["provenance_doc"]["vertices"]
        buckets: dict[str, dict] = {}
        for i in range(n_orig):
            if weights[i] == canon_weights[i]:
                continue
            region = prov[i]["region"]
            z = base["verts"][i][2]
            inknee = region.startswith("leg") and 0.30 < z < 0.66
            key = "knee-zone(leg)" if inknee else f"far:{region}"
            bones = set(weights[i]) | set(canon_weights[i])
            delta = max(abs(weights[i].get(b, 0.0) - canon_weights[i].get(b, 0.0))
                        for b in bones)
            s = buckets.setdefault(key, {"count": 0, "max_weight_delta": 0.0})
            s["count"] += 1
            if delta > s["max_weight_delta"]:
                s["max_weight_delta"] = delta
        protected_hit = [
            k for k in buckets if k.startswith("far:") and any(
                t in k for t in ("hand", "arm", "head", "neck", "digit", "toes"))
        ]
        if protected_hit:
            raise SystemExit(f"protected region weights changed: {protected_hit}")
        summary["candidates"][name] = {
            "intensity": knee_anatomy.CANDIDATES_V2[name],
            "pivot_shift_mm": round(
                math.dist(pivot, knee_anatomy.APPROVED_PIVOT_L) * 1000, 2),
            "pivot_depth_fraction": meas["approved_pivot_depth_fraction"],
            "stations_mm": meas["stations"],
            "weight_diff_buckets": {
                k: {"count": v["count"],
                    "max_weight_delta": round(v["max_weight_delta"], 6)}
                for k, v in sorted(buckets.items())},
            "screen": screen(cand, weights, layout),
        }
        payload["candidates"][name] = {
            "verts": cand["verts"],
            "weights": weights,
            "layout": layout,
        }

    for name in CANDIDATES:
        if not summary["candidates"][name]["screen"]["frozen_thresholds_pass"]:
            raise SystemExit(f"candidate {name} breaks a frozen threshold")
        shift = summary["candidates"][name]["pivot_shift_mm"]
        if shift > knee_anatomy.PIVOT_TOLERANCE_M * 1000:
            raise SystemExit(f"candidate {name} moves the pivot {shift} mm")

    out.mkdir(parents=True, exist_ok=True)
    internal = out / "_internal"
    internal.mkdir(exist_ok=True)
    (internal / "t2-payload.json").write_text(json.dumps(payload))
    (out / "t2-summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    (out / "REVIEW.md").write_text(review_md(summary), newline="\n")
    print("T2 PREPARE OK ->", out)


def review_md(summary: dict) -> str:
    rec = summary["recommended_candidate"]
    old45 = summary["baseline_old_r4_r2"]["45"]["basin_mm"]
    new45 = summary["candidates"][rec]["screen"]["45"]["basin_mm"]
    return f"""# GATE-T2 — the m1a-r6 knee under actual deformation

**Everything in this pack is PROPOSED.** Canonical data is still
m1a-r4; every weight set here is an ephemeral r6-plate evaluation that
will be regenerated at promotion. Approving this gate approves the
r6 topology + `{rec}` anatomy for canonical promotion (K2 pattern:
promotion then runs the full 73-pose deformation gate).

## Look at these first

1. `31_cmp_45_side_old.png` vs `31_cmp_45_side_new.png` — THE gate.
   Same camera. Old = the rejected bent straw. New must read as a
   knee: patellar mass, distinct thigh/shin, contained crease.
2. `33_cmp_90_side_old.png` vs `33_cmp_90_side_new.png` — 90 deg,
   same comparison.
3. `20_bend045_34.png`, `20_bend060_side.png` — the recommended
   candidate ({rec}) mid-bend.
4. `10_neutral_side.png`, `15_close_patella.png` — the neutral knee
   must stay believable (kneecap, not a cartoon bump).
5. `41_wire_45_side.png`, `43_wire_90_side.png` — proof the four
   inserted loops hold patella / handover / crease under flexion.

## The bar

At 45 deg the leg must read as a HUMAN KNEE — not a bent straw,
rubber tube, lava lamp, or a single rounded elbow arc. A numerically
green tube still fails; say so and reject.

## What changed since the rejections

- m1a-r6 topology (T1, machine-approved): four dedicated loops at
  z 0.415 / 0.440 / 0.462 / 0.492 — tuberosity, tendon/condyle base,
  patella apex + posterior crease (at the approved pivot), patella top.
- anatomy-v2 ({summary["anatomy_version"]}): per-loop features
  (patella plate with its own top border + suprapatellar recess,
  tendon ridge with paratendon hollows, tuberosity, condyle band,
  posterior masses above/below a pre-creased fold line).
- r6-plate knee weighting: near-rigid patellar plate riding the femur,
  tendon handover, proven 2.0.0 posterior hinge.

## Candidate lineup (one architecture, three intensities)

`60_*`/`61_*` subtle, `62_*`/`63_*` balanced, everything else
{rec}. Pick a different intensity if {rec} is too strong/weak —
the architecture is identical.

## Machine state (details in t2-summary.json)

- Frozen deformation thresholds: PASS for all three candidates at all
  nine bend angles (stretch ceiling 2.8 worst measured
  {summary["candidates"][rec]["screen"]["130"]["max_edge_stretch"]} at 130 deg).
- 45 deg thickness basin (regression data, not a gate): old
  {old45} mm -> new {new45} mm; the visual read matters more than the
  number.
- Pivot drift {summary["candidates"][rec]["pivot_shift_mm"]} mm
  (tolerance 2.0), depth fraction
  {summary["candidates"][rec]["pivot_depth_fraction"]} (window 0.60-0.70).
- Hands/arms/head/neck/digits/toes weights: byte-identical to
  canonical on every original vertex.

## Honest caveats

- 110-130 deg stays LBS-soft (mission-allowed); if 0-90 passes but
  deep flexion bothers you, that is a separate, later corrective
  decision — reject only if 0-90 fails.
- The suprapatellar step shows a mild polygonal facet in extreme
  close-up at neutral; real topology, not a shading artifact.
"""


# ====================================================================
# stage 2: RENDER (bpy)
# ====================================================================

def render(out: Path) -> None:
    import qa_deform as qd
    import qa_knee_geometry as qk

    payload = json.loads((out / "_internal" / "t2-payload.json").read_text())
    base = base_data.load_base_body(base_data.R4_STAGE_DIR)
    lm = base_data.load_landmarks()
    sym = base_data.load_symmetry_map(base_data.R4_STAGE_DIR)
    r6, partner = knee_topology.insert_knee_loops(base, sym)
    canon_weights = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weights.json").read_text()
    )["weights"]
    knee_idx = lm["sets"]["knee.L"]

    def mesh_for(name):
        body = dict(r6)
        body["verts"] = payload["candidates"][name]["verts"]
        return body

    def scene_with(body_dict, layout, weights):
        qd.clean_scene()
        scene = bpy.context.scene
        qd.configure_render(scene)
        body = qd.build_body(body_dict)
        arm = qd.build_armature(layout)
        qd.apply_weight_groups(body, weights)
        qd.attach_armature(body, arm)
        return scene, body, arm

    def deformed(body_dict, weights, layout, angle, hip):
        verts = [tuple(v) for v in body_dict["verts"]]
        mats = deform_checks.pose_bone_matrices(layout, knee_pose(angle, hip))
        return deform_checks.skin_vertices(verts, weights, mats)

    def knee_target(dverts):
        return tuple(sum(dverts[i][a] for i in knee_idx) / len(knee_idx)
                     for a in range(3))

    cameras: dict[str, tuple] = {}  # shared OLD-vs-NEW framing

    # ---- recommended candidate: neutral + bend strip + comparisons --
    name = RECOMMENDED
    cd = payload["candidates"][name]
    body_dict, weights, layout = mesh_for(name), cd["weights"], cd["layout"]
    scene, body, arm = scene_with(body_dict, layout, weights)
    r = qd.Renderer(scene, out)
    rest = [tuple(v) for v in body_dict["verts"]]
    kc = knee_target(rest)
    r.shoot("10_neutral_front", qd.orbit_position(kc, (0.15, -1.0, 0.05), 0.95), kc, 50.0)
    r.shoot("10_neutral_side", qd.orbit_position(kc, (1.0, 0.0, 0.02), 0.95), kc, 50.0)
    r.shoot("10_neutral_rear", qd.orbit_position(kc, (-0.15, 1.0, 0.05), 0.95), kc, 50.0)
    r.shoot("10_neutral_34front", qd.orbit_position(kc, (0.75, -0.65, 0.12), 0.95), kc, 50.0)
    r.shoot("10_neutral_34rear", qd.orbit_position(kc, (-0.75, 0.65, 0.12), 0.95), kc, 50.0)
    r.shoot("15_close_patella", qd.orbit_position(kc, (0.35, -0.9, 0.15), 0.34), kc, 60.0)
    r.shoot("16_close_posterior", qd.orbit_position(kc, (-0.35, 0.9, 0.12), 0.34), kc, 60.0)
    cameras["neutral_side"] = (qd.orbit_position(kc, (1.0, 0.0, 0.02), 0.5), kc)

    for angle, hip in ANGLES:
        qd.apply_pose(arm, knee_pose(angle, hip))
        target = knee_target(deformed(body_dict, weights, layout, angle, hip))
        side = (qd.orbit_position(target, (1.0, 0.0, 0.02), 0.5), target)
        front = (qd.orbit_position(target, (0.15, -1.0, 0.05), 0.5), target)
        q34 = (qd.orbit_position(target, (0.8, -0.6, 0.15), 0.55), target)
        r.shoot(f"20_bend{angle:03d}_side", *side, 60.0)
        r.shoot(f"20_bend{angle:03d}_front", *front, 60.0)
        r.shoot(f"20_bend{angle:03d}_34", *q34, 60.0)
        if angle == 45:
            cameras["45_side"], cameras["45_34"] = side, q34
        if angle == 90:
            cameras["90_side"] = side
        qd.clear_pose(arm)

    # NEW halves of the matched-camera comparisons
    r.shoot("30_cmp_neutral_side_new", *cameras["neutral_side"], 60.0)
    qd.apply_pose(arm, knee_pose(45, 25.0))
    r.shoot("31_cmp_45_side_new", *cameras["45_side"], 60.0)
    r.shoot("32_cmp_45_34_new", *cameras["45_34"], 60.0)
    qd.clear_pose(arm)
    qd.apply_pose(arm, knee_pose(90, 40.0))
    r.shoot("33_cmp_90_side_new", *cameras["90_side"], 60.0)
    qd.clear_pose(arm)

    # heat diagnostics on the recommended candidate
    def ul_share(wd):
        ul, ll = wd.get("UpperLeg.L", 0.0), wd.get("LowerLeg.L", 0.0)
        return ul / (ul + ll) if (ul + ll) > 0.0 else 0.0
    qd.paint_heat(body, [ul_share(w) for w in weights])
    scene.display.shading.color_type = "VERTEX"
    r.shoot("50_heat_ulshare_neutral_side", *cameras["neutral_side"], 60.0)
    qd.apply_pose(arm, knee_pose(45, 25.0))
    r.shoot("51_heat_ulshare_45_side", *cameras["45_side"], 60.0)
    qd.clear_pose(arm)
    delta = [math.dist(a, b) for a, b in zip(r6["verts"], body_dict["verts"])]
    dmax = max(delta) or 1.0
    qd.paint_heat(body, [d / dmax for d in delta])
    r.shoot("52_heat_anatomy_delta_side", *cameras["neutral_side"], 60.0)
    r.shoot("53_heat_anatomy_delta_front",
            qd.orbit_position(kc, (0.15, -1.0, 0.05), 0.5), kc, 60.0)
    scene.display.shading.color_type = "MATERIAL"

    # ---- OLD halves (rejected r4 + canonical R2 weights), same cams -
    old_layout = payload["old_layout"]
    scene, body, arm = scene_with(base, old_layout, canon_weights)
    r = qd.Renderer(scene, out)
    r.shoot("30_cmp_neutral_side_old", *cameras["neutral_side"], 60.0)
    qd.apply_pose(arm, knee_pose(45, 25.0))
    r.shoot("31_cmp_45_side_old", *cameras["45_side"], 60.0)
    r.shoot("32_cmp_45_34_old", *cameras["45_34"], 60.0)
    qd.clear_pose(arm)
    qd.apply_pose(arm, knee_pose(90, 40.0))
    r.shoot("33_cmp_90_side_old", *cameras["90_side"], 60.0)
    qd.clear_pose(arm)

    # ---- bent wireframe proofs (static deformed mesh + edge tubes) --
    wire_edges = []
    for face in r6["faces"]:
        n = len(face)
        for c in range(n):
            a, b = face[c], face[(c + 1) % n]
            if a < b:
                pa, pb = r6["verts"][a], r6["verts"][b]
                if (pa[0] > 0.02 and pb[0] > 0.02
                        and 0.36 < pa[2] < 0.58 and 0.36 < pb[2] < 0.58):
                    wire_edges.append((a, b))
    wire_shots = (("40_wire_neutral_side", 0, 0.0, "neutral_side"),
                  ("41_wire_45_side", 45, 25.0, "45_side"),
                  ("42_wire_45_34", 45, 25.0, "45_34"),
                  ("43_wire_90_side", 90, 40.0, "90_side"))
    for shot, angle, hip, cam in wire_shots:
        d = deformed(body_dict, weights, layout, angle, hip) if angle \
            else [tuple(v) for v in body_dict["verts"]]
        qd.clean_scene()
        scene = bpy.context.scene
        qd.configure_render(scene)
        qk.build_named_body(shot + "_body", {"verts": d, "faces": r6["faces"]})
        qk.build_edge_tubes(shot + "_wire", d, wire_edges, WIRE_COLOR)
        r = qd.Renderer(scene, out)
        r.shoot(shot, *cameras[cam], 60.0)

    # ---- intensity alternates: neutral side + 45 side ---------------
    for prefix, alt in (("60", "subtle"), ("62", "balanced")):
        cd = payload["candidates"][alt]
        body_dict_a = mesh_for(alt)
        scene, body, arm = scene_with(body_dict_a, cd["layout"], cd["weights"])
        r = qd.Renderer(scene, out)
        r.shoot(f"{prefix}_alt_{alt}_neutral_side", *cameras["neutral_side"], 60.0)
        qd.apply_pose(arm, knee_pose(45, 25.0))
        r.shoot(f"{int(prefix)+1:02d}_alt_{alt}_45_side", *cameras["45_side"], 60.0)
        qd.clear_pose(arm)

    print("T2 RENDER OK ->", out)


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    if not argv or argv[0] not in ("prepare", "render"):
        raise SystemExit("usage: qa_knee_t2.py prepare|render [--out DIR]")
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
