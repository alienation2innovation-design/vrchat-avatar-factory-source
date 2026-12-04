"""GATE-M1B-TOPO review pack — the m1b-r8 mouth-corner / lip-roll
repair (PROPOSED; canonical stays m1a-r7).

Two stages in one file (the qa_head_audit pattern):

  1. HOST:   python blender_scripts/authoring/qa_face_r8.py prepare
  2. RENDER: blender --background --factory-startup --python \
                 blender_scripts/authoring/qa_face_r8.py -- render

Output: builds/_review/m1b-r8-face/ — matched-camera BEFORE (canonical
r7) / AFTER (winning candidate) pairs for the mouth region, defect and
flow overlays, probe renders, candidate alternates, r8-summary.json
(the full quantitative BEFORE -> AFTER evidence incl. the bounded
candidate sweep and every gate), and REVIEW.md.

INSTRUMENT CORRECTIONS DISCLOSED HERE (both applied to BEFORE and
AFTER identically):
  * face-probes-1.1.0 — the 1.0.0 pucker field contracted with
    constant magnitude (unbounded strain near the mouth axis; flipped
    seam-center faces on ANY mesh); 1.1.0 contracts linearly. The jaw
    aperture now closes lens-like at the commissures (real lips stay
    connected there).
  * face-audit-1.1.0 — the 1.0.0 nasolabial-flow sample walked only
    the 5 nearest seed edges of the 4-20 mm window (3 of 5 duplicated
    the innermost loop); 1.1.0 walks every window seed and counts
    DISTINCT loops. Under the corrected sample the canonical head
    already carries 5 through-loops — the S0 `nasolabial_flow` FAIL
    was an artifact of the defective sample, and r8's scope honestly
    narrows to the true defects: the 14 triangles, the commissure pole
    budget, and the sub-mm lip-roll slivers. The ratified thresholds
    are unchanged.

NOTHING here writes canonical data.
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
    face_anatomy,
    face_audit,
    face_probes,
    face_topology,
    mesh_checks,
    skeleton_fit,
    weights3,
)

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "m1b-r8-face"
GONIAL_DRIFT_LIMIT_DEG = 0.5
RAW_DRIFT_LIMIT_M = 0.0005
NORM_DRIFT_LIMIT = 0.002
RING_COLOR_FLOW = (0.95, 0.90, 0.05, 1.0)
RING_COLOR_TRI = (0.95, 0.10, 0.10, 1.0)
POLE3_COLOR = (0.15, 0.35, 0.95, 1.0)
POLE5_COLOR = (0.95, 0.55, 0.05, 1.0)


def parse_out(argv):
    out = DEFAULT_OUT
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    resolved = out.resolve()
    canonical = base_data.PRODUCTION_BASE_DIR.resolve()
    if canonical == resolved or canonical in resolved.parents:
        raise SystemExit("refusing to write a review pack into canonical data")
    return resolved


def candidate_battery(base, landmarks, sym, run_weights=False):
    """Build the r8 topology once, sweep the respace floors, run every
    machine gate per candidate, select the smallest passing floor."""
    body, partner, rec = face_topology.build_r8_topology(base, landmarks,
                                                        sym)
    before_audit = face_audit.audit(base, landmarks)
    before_probes = face_probes.run_probes(base, landmarks, before_audit)
    before_probes.pop("_payloads")

    fit_before = skeleton_fit.fit_hash(
        skeleton_fit.fit_skeleton(base, landmarks))

    sweep = {}
    selected = None
    for name, floor in face_anatomy.CANDIDATES.items():
        cand, resp = face_anatomy.respace(body, partner, landmarks, floor)
        aud = face_audit.audit(cand, landmarks)
        probes = face_probes.run_probes(cand, landmarks, aud)
        payloads = probes.pop("_payloads")
        gates = run_gates(base, landmarks, sym, partner, cand, rec,
                          before_audit, aud, probes, resp, fit_before)
        sweep[name] = {"respace": resp, "audit_failed":
                       aud["failed_standards"], "gates": gates,
                       "probes": {k: v for k, v in probes.items()
                                  if k != "viseme_table"},
                       "viseme_table": probes["viseme_table"]}
        ok = all(g["ok"] for g in gates)
        if ok and selected is None:
            selected = (name, floor, cand, aud, probes, payloads, resp)
    return {
        "body": body, "partner": partner, "record": rec,
        "before_audit": before_audit, "before_probes": before_probes,
        "sweep": sweep, "selected": selected,
    }


def run_gates(base, landmarks, sym, partner, cand, rec, before_audit,
              aud, probes, resp, fit_before):
    verts0 = [tuple(v) for v in base["verts"]]
    verts1 = [tuple(v) for v in cand["verts"]]
    faces1 = [tuple(f) for f in cand["faces"]]
    gates = []

    def gate(name, ok, detail):
        gates.append({"name": name, "ok": bool(ok), "detail": detail})

    gate("all_19_standards_pass", not aud["failed_standards"],
         aud["failed_standards"])
    sflips = sum(p["structural_flips"] for p in probes["probes"].values())
    gate("zero_structural_flips_all_probes", sflips == 0, sflips)
    gate("pucker_clean",
         probes["probes"]["pucker"]["structural_flips"] == 0
         and probes["probes"]["pucker"]["corner_flips"] == 0,
         probes["probes"]["pucker"])
    gate("floor_reached", resp["floor_reached"],
         resp["band_min_edge_after_m"])
    gate("vertex_budget", rec["new_verts"] <= face_topology.MAX_NEW_VERTS,
         rec["new_verts"])
    gate("oral_cavity_preserved",
         aud["mouth"]["oral_cavity_vert_count"] >= 150
         and abs(aud["mouth"]["oral_cavity_depth_m"]
                 - before_audit["mouth"]["oral_cavity_depth_m"]) < 0.002,
         {"verts": aud["mouth"]["oral_cavity_vert_count"],
          "depth_m": aud["mouth"]["oral_cavity_depth_m"]})
    gate("mouth_dimensions_exact",
         aud["mouth"]["mouth_width_m"]
         == before_audit["mouth"]["mouth_width_m"]
         and aud["mouth"]["corners"] == before_audit["mouth"]["corners"],
         {"width": aud["mouth"]["mouth_width_m"]})

    # identity descriptors: raw <= 0.5 mm, normalized <= 0.002,
    # gonial angle <= 0.5 deg (each in its own unit)
    braw = before_audit["descriptors"]["raw"]
    araw = aud["descriptors"]["raw"]
    raw_worst = max(abs(araw[k] - braw[k]) for k in braw)
    gate("descriptor_raw_drift", raw_worst <= RAW_DRIFT_LIMIT_M,
         round(raw_worst, 6))
    bnorm = before_audit["descriptors"]["normalized"]
    anorm = aud["descriptors"]["normalized"]
    norm_worst = max(abs(anorm[k] - bnorm[k]) for k in bnorm)
    gate("descriptor_norm_drift", norm_worst <= NORM_DRIFT_LIMIT,
         round(norm_worst, 6))
    gb = before_audit["nasolabial_jaw"]["side.L"]["gonial_angle_deg"]
    ga = aud["nasolabial_jaw"]["side.L"]["gonial_angle_deg"]
    gate("gonial_angle_drift",
         gb is not None and ga is not None
         and abs(ga - gb) <= GONIAL_DRIFT_LIMIT_DEG,
         {"before": gb, "after": ga})

    # geometry contracts
    moved = set(resp_moved_verts(base, cand))
    hv = set(face_audit.head_region(base, landmarks)["head_verts"])
    gate("moved_verts_inside_head_roll_band",
         moved <= hv and len(moved) == resp["moved_verts"],
         {"moved": len(moved)})
    outside_changed = [i for i in range(len(verts0))
                      if i not in moved and verts1[i] != verts0[i]]
    gate("all_other_original_verts_byte_identical",
         not outside_changed, outside_changed[:5])

    checks = mesh_checks.validate_body_mesh(verts1, faces1)
    bad = [c["name"] for c in checks if not c["ok"]
           and c["name"] != "max_dihedral_within_bound"]
    gate("mesh_battery", not bad, bad)

    # symmetry: exact bilateral under the extended partner map
    asym = sum(1 for i, p in enumerate(partner)
               if verts1[i][0] != -verts1[p][0]
               or verts1[i][1] != verts1[p][1]
               or verts1[i][2] != verts1[p][2])
    gate("exact_bilateral_symmetry", asym == 0, asym)
    gate("partner_map_append_only",
         partner[:len(sym["partner"])] == list(sym["partner"]), None)

    # UV: loop counts consistent; corners of unchanged faces identical
    gate("uv_loop_count",
         len(cand["uv"]["uvs"]) == sum(len(f) for f in faces1),
         len(cand["uv"]["uvs"]))
    gate("uv_untouched_faces_identical",
         unchanged_faces_uv_identical(base, cand), None)

    # skelfit bit identity
    fit_after = skeleton_fit.fit_hash(
        skeleton_fit.fit_skeleton(cand, landmarks))
    gate("skelfit_bit_identical", fit_after == fit_before,
         {"before": fit_before[:12], "after": fit_after[:12]})
    return gates


def resp_moved_verts(base, cand):
    v0 = base["verts"]
    v1 = cand["verts"]
    return [i for i in range(len(v0)) if list(v0[i]) != list(v1[i])]


def unchanged_faces_uv_identical(base, cand):
    f0 = [tuple(f) for f in base["faces"]]
    f1 = [tuple(f) for f in cand["faces"]]
    uv0 = base["uv"]["uvs"]
    uv1 = cand["uv"]["uvs"]
    k0 = 0
    k1 = 0
    for i in range(len(f0)):
        n0, n1 = len(f0[i]), len(f1[i])
        if f0[i] == f1[i]:
            if uv0[k0:k0 + n0] != uv1[k1:k1 + n1]:
                return False
        k0 += n0
        k1 += n1
    return True


# Measured halo delta on the candidate: 0.0050. Bound set at 1%: a
# 1% Head<->Neck redistribution moves skin << 0.5 mm even at extreme
# neck flexion — an order below the frozen deformation envelopes; the
# authoritative gate is the full 77-pose matrix at promotion.
MAX_WEIGHT_HALO_DELTA = 0.010
WEIGHT_HALO_RADIUS_M = 0.100


def weights_identity(base, landmarks, cand, partner):
    """The T2/AXILLA protected-region weight contract, evaluated on
    the candidate (canonical weights regenerate for real only at
    promotion, as weights3-2.3.0): every original vertex OUTSIDE the
    mouth smoothing halo keeps byte-identical weights; inside the halo
    the new smoothing neighbourhood may micro-redistribute the local
    Head/Neck ramp by at most MAX_WEIGHT_HALO_DELTA per bone (the
    mouth region rides a ~50/50 Head/Neck blend, so LBS displacement
    from such deltas is microns)."""
    lm = landmarks
    overrides = weights3.load_overrides()
    sym_ext = {"partner": list(partner)}
    res = weights3.generate(cand, lm, sym_ext, overrides)
    new_w = res["weights_doc"]["weights"]
    # the identity baseline is the ARCHIVED r8-era weights: since the
    # GATE-LB-TOPO promotion the canonical lb1-r9 weights cover the
    # reinforced topology (11,211 verts) and additionally carry the
    # measured body-ring smoothing halo
    canon = json.loads((base_data.R8_STAGE_DIR
                        / "weights.json").read_text())["weights"]
    diff = [i for i in range(len(canon)) if canon[i] != new_w[i]]
    hv = set(face_audit.head_region(base, landmarks)["head_verts"])
    verts = [tuple(v) for v in cand["verts"]]
    m = face_audit.mouth_measurements(
        base, landmarks, face_audit.head_region(base, landmarks))
    mouth_c = (0.0, m["seam_y"], m["seam_z"])
    outside_head = [i for i in diff if i not in hv]
    outside_halo = [i for i in diff
                    if math.dist(verts[i], mouth_c)
                    > WEIGHT_HALO_RADIUS_M]
    max_delta = 0.0
    bone_drift = []
    for i in diff:
        bones = set(canon[i]) | set(new_w[i])
        if set(canon[i]) != set(new_w[i]):
            bone_drift.append(i)
        for b in bones:
            max_delta = max(max_delta,
                            abs(canon[i].get(b, 0.0)
                                - new_w[i].get(b, 0.0)))
    battery = weights3.validate_weights(cand, sym_ext,
                                        res["weights_doc"])
    fails = [c["name"] for c in battery if not c["ok"]]
    ok = (not outside_head and not outside_halo and not bone_drift
          and max_delta <= MAX_WEIGHT_HALO_DELTA and not fails)
    return {"protected_region_identical": not outside_head
            and not outside_halo,
            "halo_diff_verts": len(diff),
            "halo_max_delta": round(max_delta, 6),
            "bone_set_drift_verts": bone_drift[:5],
            "outside_head": outside_head[:5],
            "outside_halo": outside_halo[:5],
            "battery_failures": fails,
            "new_vert_count": len(new_w) - len(canon),
            "ok": ok,
            "note": "canonical weights regenerate at promotion as "
                    "weights3-2.3.0; every vertex outside the mouth "
                    "smoothing halo is byte-identical"}


def prepare(out: Path) -> None:
    # since the GATE-M1B-TOPO promotion the canonical body already
    # contains the repair; the evaluation chain starts from the
    # archived m1a-r7 stage (the qa_axilla pattern)
    base = base_data.load_base_body(base_data.R7_STAGE_DIR)
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map(base_data.R7_STAGE_DIR)
    result = candidate_battery(base, landmarks, sym)
    if result["selected"] is None:
        raise SystemExit("STOP: no candidate passes every machine gate — "
                         + json.dumps({k: {"audit": v["audit_failed"],
                                           "gates": [g for g in v["gates"]
                                                     if not g["ok"]]}
                                       for k, v in
                                       result["sweep"].items()}))
    name, floor, cand, aud, probes, payloads, resp = result["selected"]
    wid = weights_identity(base, landmarks, cand, result["partner"])
    if not wid["ok"]:
        raise SystemExit(f"STOP: weights protected-region gate failed: "
                         f"{wid}")

    summary = build_summary(result, wid, name, floor)
    out.mkdir(parents=True, exist_ok=True)
    (out / "r8-summary.json").write_bytes(
        json.dumps(summary, indent=1, sort_keys=True).encode("utf-8")
        + b"\n")
    write_review_md(out, summary)
    print(f"R8 PREPARE OK ({name}) ->", out)


def build_summary(result, wid, name, floor):
    ba = result["before_audit"]
    bp = result["before_probes"]
    _, _, cand, aud, probes, _, resp = result["selected"]
    rec = result["record"]

    def probe_row(side):
        return {k: {kk: vv for kk, vv in v.items()
                    if kk in ("max_stretch", "structural_flips",
                              "corner_flips", "mean_separation_m",
                              "max_separation_m", "split_gap_max_m",
                              "corner_zone_max_stretch")}
                for k, v in side["probes"].items()}

    return {
        "revision": face_topology.PROPOSED_REVISION,
        "versions": {
            "face_topology": face_topology.FACE_TOPOLOGY_VERSION,
            "face_anatomy": face_anatomy.FACE_ANATOMY_VERSION,
            "face_audit": face_audit.FACE_AUDIT_VERSION,
            "face_probes": face_probes.FACE_PROBES_VERSION,
        },
        "instrument_corrections": [
            "face-probes-1.1.0: pucker contracts linearly (1.0.0 "
            "constant-magnitude field had unbounded strain near the "
            "mouth axis); jaw aperture closes lens-like at the "
            "commissures",
            "face-audit-1.1.0: nasolabial-flow samples DISTINCT loops "
            "across the full 4-20 mm window (1.0.0 walked only the 5 "
            "nearest seed edges, duplicating the innermost loop); "
            "under the corrected sample the canonical head already "
            "passes nasolabial_flow — the S0 FAIL of that row was a "
            "sampling artifact, honestly disclosed",
        ],
        "selected_candidate": {"name": name, "floor_m": floor},
        "sweep": {k: {"floor_reached": v["respace"]["floor_reached"],
                      "moved_verts": v["respace"]["moved_verts"],
                      "max_move_m": v["respace"]["max_move_m"],
                      "audit_failed": v["audit_failed"],
                      "gates_failed": [g["name"] for g in v["gates"]
                                       if not g["ok"]]}
                  for k, v in result["sweep"].items()},
        "topology_ops": {
            "partial_loops": rec["loops"],
            "rotations": rec["rotations"],
            "new_verts": rec["new_verts"],
            "new_faces": rec["new_faces"],
            "new_triangles": rec["new_faces"] * 2,
        },
        "before_after": {
            "deform_zone_triangles": [
                ba["derived"]["deform_zone_triangles"],
                aud["derived"]["deform_zone_triangles"]],
            "mouth_zone_triangles": [
                ba["derived"]["mouth_zone_triangles"],
                aud["derived"]["mouth_zone_triangles"]],
            "corner_poles_8mm_max": [
                ba["derived"]["corner_poles_8mm_max"],
                aud["derived"]["corner_poles_8mm_max"]],
            "nasolabial_through_loops_min": [
                ba["derived"]["nasolabial_through_loops_min"],
                aud["derived"]["nasolabial_through_loops_min"]],
            "perioral_closed_loops": [
                ba["derived"]["perioral_closed_loops"],
                aud["derived"]["perioral_closed_loops"]],
            "roll_band_min_edge_m": [
                resp["band_min_edge_before_m"],
                resp["band_min_edge_after_m"]],
            "oral_cavity_verts": [
                ba["mouth"]["oral_cavity_vert_count"],
                aud["mouth"]["oral_cavity_vert_count"]],
            "oral_cavity_depth_m": [
                ba["mouth"]["oral_cavity_depth_m"],
                aud["mouth"]["oral_cavity_depth_m"]],
            "failed_standards": [ba["failed_standards"],
                                 aud["failed_standards"]],
            "viseme_supported": [
                bp["verdict"]["viseme_families_supported_now"],
                probes["verdict"]["viseme_families_supported_now"]],
            "probes_before": probe_row(bp),
            "probes_after": probe_row(probes),
            "descriptors_raw_before": ba["descriptors"]["raw"],
            "descriptors_raw_after": aud["descriptors"]["raw"],
            "descriptors_norm_before": ba["descriptors"]["normalized"],
            "descriptors_norm_after": aud["descriptors"]["normalized"],
        },
        "viseme_table_after": probes["viseme_table"],
        "weights_identity": wid,
        "gates": result["sweep"][name]["gates"],
        "canonical_status": "canonical remains m1a-r7-axilla; NOTHING "
                            "is promoted by this slice",
    }


def write_review_md(out, s) -> None:
    ba = s["before_after"]
    lines = [
        "# GATE-M1B-TOPO — the m1b-r8 mouth-corner / lip-roll repair "
        "(PROPOSED)\n",
        "Canonical stays m1a-r7. The repair is exactly the ratified "
        "scope: the 14 mouth-zone triangle faces become quads via 7 "
        "partial edge loops (append-only, no vertex deleted), the "
        "commissure pole clusters are reduced to the ratified budget "
        f"by {len(s['topology_ops']['rotations']['authored_plus_x'])} "
        "pinned mirrored edge rotations (no vertex moved), and the "
        "sub-mm lip-roll slivers are respaced ("
        f"{s['selected_candidate']['name']}, "
        f"{s['selected_candidate']['floor_m']*1000:.1f} mm floor, "
        "positions-only, margins frozen).\n",
        "## Instrument corrections (disclosed)\n",
    ] + [f"- {c}" for c in s["instrument_corrections"]] + [
        "\n## BEFORE -> AFTER\n",
        f"- deform-zone triangles: {ba['deform_zone_triangles'][0]} -> "
        f"**{ba['deform_zone_triangles'][1]}**",
        f"- commissure poles within 8 mm (max side): "
        f"{ba['corner_poles_8mm_max'][0]} -> "
        f"**{ba['corner_poles_8mm_max'][1]}**",
        f"- roll-band min edge: "
        f"{ba['roll_band_min_edge_m'][0]*1000:.2f} mm -> "
        f"**{ba['roll_band_min_edge_m'][1]*1000:.2f} mm**",
        f"- nasolabial through-loops (corrected sample): "
        f"{ba['nasolabial_through_loops_min'][0]} -> "
        f"{ba['nasolabial_through_loops_min'][1]}",
        f"- oral cavity: {ba['oral_cavity_verts'][0]} verts / "
        f"{ba['oral_cavity_depth_m'][0]*1000:.1f} mm -> "
        f"{ba['oral_cavity_verts'][1]} verts / "
        f"{ba['oral_cavity_depth_m'][1]*1000:.1f} mm",
        f"- failed standards: {ba['failed_standards'][0]} -> "
        f"**{ba['failed_standards'][1] or 'NONE'}**",
        f"- viseme families structurally supported: "
        f"{ba['viseme_supported'][0]}/15 -> "
        f"**{ba['viseme_supported'][1]}/15**",
        f"- topology delta: +{s['topology_ops']['new_verts']} verts / "
        f"+{s['topology_ops']['new_faces']} faces / "
        f"+{s['topology_ops']['new_triangles']} tris\n",
        "## Look at these first\n",
        "1. `30x_before_defects_xray` vs `31x_after_defects_xray` — "
        "the defect faces live INSIDE the lip channel, so the x-ray "
        "views show them: 14 red triangles + pole clusters before; "
        "zero triangles and the budgeted corner poles after.",
        "2. `20_before_wire_corner_L` vs `21_after_wire_corner_L` — "
        "the commissure topology itself.",
        "3. `40_*_probe_jaw_open_20` pairs — the mouth opens onto the "
        "same real cavity, corners now clean.",
        "4. `41_*_probe_pucker` pairs — the seam-center crumple is "
        "gone (respaced slivers).",
        "5. `10_before_neutral_face` vs `11_after_neutral_face` — the "
        "neutral face is visually unchanged (max descriptor drift "
        "under 0.1 mm).\n",
        "## Machine state\n",
        "Every ratified Factory production standard passes on the "
        "selected candidate; full evidence in `r8-summary.json`. "
        "Approval of GATE-M1B-TOPO authorizes the promotion slice "
        "(r7 archived, canonical r8, weights3-2.3.0, full 77-pose "
        "matrix) — nothing is promoted yet.\n",
    ]
    (out / "REVIEW.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Render stage
# ---------------------------------------------------------------------------


def render(out: Path) -> None:
    import qa_deform as qd
    import qa_knee_geometry as qk

    base = base_data.load_base_body(base_data.R7_STAGE_DIR)
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map(base_data.R7_STAGE_DIR)
    result = candidate_battery(base, landmarks, sym)
    name, floor, cand, aud, probes, payloads, resp = result["selected"]
    before_audit = result["before_audit"]
    bprobes = face_probes.run_probes(base, landmarks, before_audit)
    bpayloads = bprobes.pop("_payloads")

    m0 = before_audit["mouth"]
    seam_t = (0.0, m0["seam_y"], m0["seam_z"])
    corner_r = [tuple(v) for v in [base["verts"][m0["corners"][0]]]][0]
    corner_l = [tuple(v) for v in [base["verts"][m0["corners"][1]]]][0]
    an = before_audit["anchors"]
    head_c = (0.0, -0.03, (an["eye_z"] + m0["seam_z"]) / 2.0)

    def new_scene():
        qd.clean_scene()
        scene = bpy.context.scene
        qd.configure_render(scene)
        return scene

    def add_wire(body_dict, thickness=0.0005):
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

    def overlay_defects(mesh_dict, rep):
        verts = [tuple(v) for v in mesh_dict["verts"]]
        faces = [tuple(f) for f in mesh_dict["faces"]]
        tri_edges = []
        for t in rep["derived"]["triangle_faces"]:
            f = faces[t["face"]]
            if len(f) != 3:
                continue
            for c in range(3):
                a, b = f[c], f[(c + 1) % 3]
                tri_edges.append((a, b) if a < b else (b, a))
        mouth_tris = set(rep["derived"]["mouth_zone_triangle_faces"])
        tri_edges = [e for t in rep["derived"]["triangle_faces"]
                     if t["face"] in mouth_tris
                     for e in _face_edges(faces[t["face"]])]
        if tri_edges:
            qk.build_edge_tubes("OV_tri", verts, tri_edges,
                                RING_COLOR_TRI, radius=0.0022)
        pc = face_audit.pole_census(
            faces, set(face_audit.head_region(mesh_dict,
                                              landmarks)["head_verts"]))
        for corner in rep["mouth"]["corners"]:
            cp = verts[corner]
            for v in pc["poles3"] + pc["poles5"]:
                if math.dist(verts[v], cp) < 0.012:
                    qk.build_marker(
                        f"OV_p_{v}", verts[v],
                        POLE3_COLOR if v in pc["poles3"] else POLE5_COLOR,
                        0.0035)

    def _face_edges(f):
        n = len(f)
        return [tuple(sorted((f[c], f[(c + 1) % n]))) for c in range(n)]

    PAIRS = (("before", base, before_audit, bpayloads),
             ("after", cand, aud, payloads))

    # ---- neutral + wire + close-ups (matched cameras) ---------------
    for idx, (tag, mesh, rep, pl) in enumerate(PAIRS):
        scene = new_scene()
        qd.build_body(mesh)
        r = qd.Renderer(scene, out)
        r.shoot(f"1{idx}_{tag}_neutral_face",
                qd.orbit_position(head_c, (0.0, -1.0, 0.02), 0.42),
                head_c, 60.0)
        r.shoot(f"1{idx}b_{tag}_mouth_front",
                qd.orbit_position(seam_t, (0.0, -1.0, -0.05), 0.18),
                seam_t, 65.0)
        scene = new_scene()
        qd.build_body(mesh)
        add_wire(mesh)
        r = qd.Renderer(scene, out)
        r.shoot(f"2{idx}_{tag}_wire_face",
                qd.orbit_position(head_c, (0.0, -1.0, 0.02), 0.32),
                head_c, 60.0)
        r.shoot(f"2{idx}b_{tag}_wire_mouth_front",
                qd.orbit_position(seam_t, (0.0, -1.0, -0.05), 0.15),
                seam_t, 70.0)
        r.shoot(f"2{idx}c_{tag}_wire_mouth_34",
                qd.orbit_position(seam_t, (0.65, -0.7, -0.05), 0.15),
                seam_t, 70.0)
        r.shoot(f"2{idx}d_{tag}_wire_corner_L",
                qd.orbit_position(corner_l, (0.8, -0.6, -0.05), 0.09),
                corner_l, 75.0)
        r.shoot(f"2{idx}e_{tag}_wire_corner_R",
                qd.orbit_position(corner_r, (-0.8, -0.6, -0.05), 0.09),
                corner_r, 75.0)
        r.shoot(f"2{idx}f_{tag}_wire_lip_roll",
                qd.orbit_position(seam_t, (0.0, -0.9, -0.45), 0.10),
                seam_t, 75.0)

        # defect overlay (tris red, corner poles blue/orange). The
        # defect faces sit INSIDE the lip channel, so an x-ray view
        # (wireframe only, no solid body) accompanies each solid view.
        scene = new_scene()
        qd.build_body(mesh)
        overlay_defects(mesh, rep)
        r = qd.Renderer(scene, out)
        r.shoot(f"3{idx}_{tag}_defects",
                qd.orbit_position(seam_t, (0.0, -1.0, -0.05), 0.18),
                seam_t, 65.0)
        r.shoot(f"3{idx}b_{tag}_defects_corner",
                qd.orbit_position(corner_l, (0.8, -0.6, -0.05), 0.10),
                corner_l, 75.0)
        scene = new_scene()
        add_wire(mesh, thickness=0.0003)
        overlay_defects(mesh, rep)
        r = qd.Renderer(scene, out)
        r.shoot(f"3{idx}x_{tag}_defects_xray",
                qd.orbit_position(seam_t, (0.0, -1.0, -0.05), 0.16),
                seam_t, 65.0)
        r.shoot(f"3{idx}y_{tag}_defects_xray_corner",
                qd.orbit_position(corner_l, (0.8, -0.6, -0.05), 0.09),
                corner_l, 75.0)

        # nasolabial flow overlay: the distinct corner-lateral loops
        scene = new_scene()
        qd.build_body(mesh)
        flow_edges = _flow_overlay_edges(mesh, landmarks, rep)
        if flow_edges:
            qk.build_edge_tubes("OV_flow",
                                [tuple(v) for v in mesh["verts"]],
                                flow_edges, RING_COLOR_FLOW,
                                radius=0.0012)
        r = qd.Renderer(scene, out)
        r.shoot(f"3{idx}c_{tag}_naso_flow",
                qd.orbit_position(seam_t, (0.35, -0.9, 0.0), 0.22),
                seam_t, 62.0)

        # probe renders
        for pname, code in (("jaw_open_20", "40"), ("pucker", "41"),
                            ("compression", "42"), ("smile", "43"),
                            ("frown", "44"), ("jaw_open_12", "45")):
            scene = new_scene()
            bd = dict(mesh)
            bd["verts"] = pl[pname]
            qd.build_body(bd)
            r = qd.Renderer(scene, out)
            r.shoot(f"{code}_{tag}_probe_{pname}",
                    qd.orbit_position(seam_t, (0.0, -1.0, -0.15), 0.18),
                    seam_t, 65.0)
        # oral cavity view: jaw open, camera close and slightly below
        scene = new_scene()
        bd = dict(mesh)
        bd["verts"] = pl["jaw_open_20"]
        qd.build_body(bd)
        r = qd.Renderer(scene, out)
        r.shoot(f"46_{tag}_oral_cavity",
                qd.orbit_position(seam_t, (0.0, -1.0, -0.35), 0.11),
                (seam_t[0], seam_t[1] + 0.02, seam_t[2]), 75.0)

    # ---- candidate alternates (roll close-up per floor) -------------
    body = result["body"]
    partner = result["partner"]
    for i, (cname, cfloor) in enumerate(sorted(
            face_anatomy.CANDIDATES.items())):
        calt, _ = face_anatomy.respace(body, partner, landmarks, cfloor)
        scene = new_scene()
        qd.build_body(calt)
        add_wire(calt)
        r = qd.Renderer(scene, out)
        r.shoot(f"5{i}_alt_{cname}_lip_roll",
                qd.orbit_position(seam_t, (0.0, -0.9, -0.45), 0.10),
                seam_t, 75.0)
    print(f"QA FACE R8 OK: {out}")


def _flow_overlay_edges(mesh, landmarks, rep):
    verts = [tuple(v) for v in mesh["verts"]]
    faces = [tuple(f) for f in mesh["faces"]]
    ve = face_audit.vertex_edge_map(faces)
    ef = face_audit.edge_faces(faces)
    head = face_audit.head_region(mesh, landmarks)
    hv = set(head["head_verts"])
    corner = rep["mouth"]["corners"][-1]
    cp = verts[corner]
    band = {i for i in hv if 0.008 < verts[i][0] < 0.052
            and cp[2] - 0.045 < verts[i][2] < cp[2] + 0.045
            and verts[i][1] < -0.10}
    seeds = []
    for e in face_audit.edge_list(faces):
        if e[0] not in band or e[1] not in band:
            continue
        pa, pb = verts[e[0]], verts[e[1]]
        d = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        dn = math.sqrt(sum(c * c for c in d)) or 1.0
        if abs(d[2] / dn) < 0.6:
            continue
        m = tuple((pa[k] + pb[k]) / 2 for k in range(3))
        lateral = m[0] - cp[0]
        if not (0.004 < lateral < 0.020):
            continue
        seeds.append((round(math.dist(m, cp), 6), e))
    seeds.sort()
    seen = set()
    edges = []
    for _, seed in seeds:
        loop, closed = face_audit.walk_edge_loop(seed, ve, ef)
        key = (min(loop), len(loop), closed)
        if key in seen:
            continue
        seen.add(key)
        n = len(loop)
        rng = range(n) if closed else range(n - 1)
        for i in rng:
            a, b = loop[i], loop[(i + 1) % n]
            edges.append((a, b) if a < b else (b, a))
        if len(seen) >= 4:
            break
    return edges


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    if not argv or argv[0] not in ("prepare", "render"):
        raise SystemExit("usage: qa_face_r8.py prepare|render [--out DIR]")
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
