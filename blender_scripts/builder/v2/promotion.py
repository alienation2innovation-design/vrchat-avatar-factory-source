"""Canonical promotion chain (host interpreter only) — m1a-r4 stage ->
m1a-r6 knee -> m1a-r7 axilla -> m1b-r8 face -> the lb1-r9-body
CANONICAL revision.

The canonical production body is produced in five byte-frozen stages:

  1. Blender ingestion (authoring/ingest_base.py) -> the m1a-r4 STAGE
     (archived at data/production_base/history/m1a-r4/; re-ingestion
     reproduces it byte-identically, integration-tested).
  2. The GATE-T2 knee chain: T1 loop insertion + anatomy-v2
     'pronounced' -> the m1a-r6 STAGE (archived at history/m1a-r6/;
     this module re-derives it and byte-verifies against the archive).
  3. The GATE-AXILLA chain: three axilla fold rings per side
     (axilla_topology) + the approved DEEP 10 mm pit rest reserve
     (axilla_anatomy) -> the m1a-r7 STAGE (archived at
     history/m1a-r7/).
  4. The GATE-M1B-TOPO face chain: 7 pinned partial loops + 4 pinned
     commissure rotations (face_topology) + the approved floor10
     lip-roll respace (face_anatomy) -> the m1b-r8 STAGE (archived at
     history/m1b-r8/ together with its era's weights, calibration and
     landmark artifacts; the derived stage AND its weights3-2.3.0
     weights are byte-verified against the archive on every run).
  5. The GATE-LB-TOPO body chain: the LB-1B0 reinforcement rings
     (body_topology — thigh/shin/waist-abdomen/hip-glute, +344 verts)
     -> the lb1-r9-body canonical revision, byte-verified against the
     reviewed candidate hashes, with canonical weights regenerated as
     weights3-2.4.0 (r6-plate knee + r7-recess axilla profiles) and
     the promotion record appended to provenance.

Every gate re-proves before anything is returned: all stage
identities, insertion budget/append-only contracts, the full
topological symmetry proof, the canonical body/landmark batteries, the
frozen 54-bone fit (BIT-identical through the axilla, face AND body
chains — no landmark vertex is ever displaced), the ratified face
standards + viseme substrate on the promoted body, and the complete
weights contract battery. `promote()` never writes; the CLI wrapper
(authoring/promote_base.py) is the only canonical writer.
"""

from __future__ import annotations

import math
from pathlib import Path

from builder.v2 import (
    axilla_anatomy,
    axilla_topology,
    base_data,
    body_topology,
    face_anatomy,
    face_audit,
    face_probes,
    face_topology,
    knee_anatomy,
    knee_topology,
    skeleton_fit,
    symmetry,
    weights3,
)

PROMOTED_REVISION = "lb1-r9-body"
FACE_STAGE_REVISION = "m1b-r8-face"
AXILLA_STAGE_REVISION = "m1a-r7-axilla"
KNEE_STAGE_REVISION = "m1a-r6-knee-topology"
APPROVED_KNEE_CANDIDATE = "pronounced"
APPROVED_AXILLA_CANDIDATE = "deep"
APPROVED_FACE_CANDIDATE = "floor10"
# The r8-era weights version, replayed for the archive byte-proof.
FACE_STAGE_WEIGHTS_VERSION = "weights3-2.3.0"

# Gary's visual approvals (recorded in the named brief review logs).
KNEE_APPROVAL = {
    "gate": "GATE-T2",
    "approved_by": "Gary Barrios",
    "date": "2026-08-26",
    "candidate": APPROVED_KNEE_CANDIDATE,
    "review_pack": "builds/_review/m1a-r6-t2-knee-anatomy",
    "record": "briefs/production-base.md",
}
AXILLA_APPROVAL = {
    "gate": "GATE-AXILLA",
    "approved_by": "Gary Barrios",
    "date": "2026-08-26",
    "candidate": APPROVED_AXILLA_CANDIDATE,
    "review_pack": "builds/_review/m1a-r7-axilla",
    "record": "briefs/production-base.md",
}
FACE_APPROVAL = {
    "gate": "GATE-M1B-TOPO",
    "approved_by": "Gary Barrios",
    "date": "2026-08-26",
    "candidate": APPROVED_FACE_CANDIDATE,
    "reviewed_commit": "5f42c3b",
    "review_pack": "builds/_review/m1b-r8-face",
    "record": "briefs/m1b-face.md",
}
# Backward-compatible aliases (the knee-era names).
APPROVAL = KNEE_APPROVAL
APPROVED_CANDIDATE = APPROVED_KNEE_CANDIDATE


class PromotionError(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PromotionError(message)


def _require_all_pass(title: str, checks: list[dict]) -> None:
    failures = [c for c in checks if not c["ok"]]
    _require(not failures, f"{title} failed: "
             + "; ".join(f"{c['name']} expected {c['expected']} actual {c['actual']}"
                         for c in failures[:6]))


def promote(stage_dir: Path | None = None) -> dict:
    """Run the full r4 -> r6 promotion chain and return the canonical
    documents: {"base_body", "symmetry_map", "provenance", "weights",
    "weight_provenance"}. Deterministic; byte-identical on re-run."""
    stage = Path(stage_dir) if stage_dir is not None else base_data.R4_STAGE_DIR

    r4 = base_data.load_base_body(stage)
    r4_sym = base_data.load_symmetry_map(stage)
    r4_prov = base_data.load_provenance(stage)
    landmarks = base_data.load_landmarks()  # frozen, shared by both stages
    overrides = weights3.load_overrides()

    # ---- gate: the stage IS the frozen r4 revision -------------------
    r4_hash = base_data.canonical_mesh_hash(r4)
    _require(r4_hash == knee_anatomy.R4_CANONICAL_MESH_HASH,
             f"r4 stage mesh hash drifted: {r4_hash}")
    _require_all_pass("r4 stage body battery",
                      base_data.validate_base_body(r4, r4_sym, revision="m1a-r4"))

    # ---- T1: loop insertion ------------------------------------------
    inserted, partner = knee_topology.insert_knee_loops(r4, r4_sym)
    n4 = len(r4["verts"])
    _require(len(inserted["verts"]) - n4 == knee_topology.EXPECTED_NEW_VERTS,
             "insertion vertex budget violated")
    _require(len(inserted["faces"]) - len(r4["faces"]) == knee_topology.EXPECTED_NEW_FACES,
             "insertion face budget violated")
    _require(all(inserted["verts"][i] == v for i, v in enumerate(r4["verts"])),
             "append-only vertex contract violated")
    _require(partner[:n4] == r4_sym["partner"],
             "symmetry-map extension is not append-only")

    # ---- T2: the approved knee anatomy candidate ---------------------
    body = knee_anatomy.candidate_v2(inserted, partner, APPROVED_KNEE_CANDIDATE)
    sym = knee_topology.extended_symmetry(r4_sym, partner)

    verts = [tuple(v) for v in body["verts"]]
    faces = [tuple(f) for f in body["faces"]]
    _require_all_pass("extended symmetry proof (r6)",
                      symmetry.verify_symmetry_map(verts, faces, partner))
    _require_all_pass("r6 stage body battery",
                      base_data.validate_base_body(
                          body, sym, revision=KNEE_STAGE_REVISION))
    _require_all_pass("landmark battery (r6)",
                      base_data.validate_landmarks(body, landmarks, sym))

    # ---- frozen 54-bone fit + approved-pivot guard -------------------
    layout = skeleton_fit.fit_skeleton(body, landmarks)
    _require_all_pass("skeleton fit battery",
                      skeleton_fit.validate_fit(body, layout))
    pivot = layout["bones"]["LowerLeg.L"]["head"]
    shift = math.dist(pivot, knee_anatomy.APPROVED_PIVOT_L)
    _require(shift <= knee_anatomy.PIVOT_TOLERANCE_M,
             f"knee pivot drifted {shift * 1000:.2f} mm from the approved pivot")
    meas = knee_anatomy.knee_measurements(body, landmarks)
    lo, hi = knee_anatomy.PIVOT_FRACTION_WINDOW
    _require(lo <= meas["approved_pivot_depth_fraction"] <= hi,
             "approved pivot left the depth-fraction window")

    # ---- the r6 stage provenance (byte-frozen wording) ---------------
    provenance = dict(r4_prov)
    provenance["geometry_revision"] = KNEE_STAGE_REVISION
    canonical = dict(r4_prov["canonical"])
    canonical.update({
        "vert_count": len(verts),
        "face_count": len(faces),
        "loop_count": sum(len(f) for f in faces),
        "triangle_count": base_data.EXPECTATIONS[KNEE_STAGE_REVISION]["triangles"],
        "topology_hash": base_data.R6_TOPOLOGY_HASH,
        "canonical_mesh_hash": base_data.canonical_mesh_hash(body),
        "uv_hash": base_data.uv_hash(body),
        "symmetry_map_hash": base_data.symmetry_map_hash(sym),
        "landmark_hash": base_data.landmark_hash(landmarks),
    })
    provenance["canonical"] = canonical
    provenance["knee_promotion"] = {
        "revision": KNEE_STAGE_REVISION,
        "approval": KNEE_APPROVAL,
        "chain": [
            "ingest m1a-r4 (Blender ingest-base-1.0.0; byte-frozen stage "
            "at data/production_base/history/m1a-r4/)",
            f"knee loop insertion ({knee_topology.KNEE_TOPOLOGY_VERSION}, host)",
            f"knee anatomy-v2 candidate {APPROVED_KNEE_CANDIDATE!r} "
            f"({knee_anatomy.ANATOMY_V2_VERSION}, intensity "
            f"{knee_anatomy.CANDIDATES_V2[APPROVED_KNEE_CANDIDATE]}, host)",
        ],
        "loop_stations_z": list(knee_topology.LOOP_STATIONS),
        "added": {"verts": knee_topology.EXPECTED_NEW_VERTS,
                  "faces": knee_topology.EXPECTED_NEW_FACES,
                  "triangles": 2 * knee_topology.EXPECTED_NEW_FACES},
        "knee_weight_profile": weights3.CANONICAL_KNEE_PROFILE,
        "approved_pivot": {
            "r4_literal": list(knee_anatomy.APPROVED_PIVOT_L),
            "r6_fit": [pivot[0], pivot[1], pivot[2]],
            "shift_mm": round(shift * 1000, 3),
            "depth_fraction": meas["approved_pivot_depth_fraction"],
            "tolerance_mm": knee_anatomy.PIVOT_TOLERANCE_M * 1000,
        },
        "previous": {
            "revision": "m1a-r4",
            "canonical_mesh_hash": r4_prov["canonical"]["canonical_mesh_hash"],
            "symmetry_map_hash": r4_prov["canonical"]["symmetry_map_hash"],
            "uv_hash": r4_prov["canonical"]["uv_hash"],
            "topology_hash": r4_prov["canonical"]["topology_hash"],
            "skeleton_fit_hash_v2": r4_prov["skeleton_fit"]["fit_hash"],
            "skeleton_fit_hash_v1": skeleton_fit.SKELETON_FIT_V1_HASH,
            "stage_archive": "history/m1a-r4/",
            "note": "the r4 stage remains reproducible: Blender ingestion "
                    "regenerates it byte-identically; this promotion is the "
                    "only path from it to the canonical revision",
        },
    }
    fit_block = dict(r4_prov["skeleton_fit"])
    fit_block["fit_hash"] = skeleton_fit.fit_hash(layout)
    provenance["skeleton_fit"] = fit_block

    # ---- gate: the derived r6 stage matches the archive byte-for-byte
    r6_docs = {"base_body.json": body, "symmetry_map.json": sym,
               "provenance.json": provenance}
    for name, doc in r6_docs.items():
        archived = (base_data.R6_STAGE_DIR / name).read_bytes()
        derived = base_data.canonical_json_bytes(doc) + b"\n"
        _require(derived == archived,
                 f"derived r6 stage {name} does not match the archive — STOP")

    # ---- m1a-r7: axilla fold rings (append-only, STOP-checked) -------
    r7, partner7 = axilla_topology.insert_axilla_loops(body, sym)
    n6 = len(body["verts"])
    _require(len(r7["verts"]) - n6 == axilla_topology.EXPECTED_NEW_VERTS,
             "axilla insertion vertex budget violated")
    _require(all(r7["verts"][i] == v for i, v in enumerate(body["verts"])),
             "axilla append-only vertex contract violated")
    _require(partner7[:n6] == sym["partner"],
             "axilla symmetry-map extension is not append-only")

    # ---- the approved DEEP rest reserve ------------------------------
    body7 = axilla_anatomy.candidate(
        r7, partner7, APPROVED_AXILLA_CANDIDATE, landmarks, layout)
    sym7 = axilla_topology.extended_symmetry(sym, partner7)
    verts7 = [tuple(v) for v in body7["verts"]]
    faces7 = [tuple(f) for f in body7["faces"]]
    _require_all_pass("extended symmetry proof (r7)",
                      symmetry.verify_symmetry_map(verts7, faces7, partner7))
    _require_all_pass("r7 stage body battery",
                      base_data.validate_base_body(
                          body7, sym7, revision=AXILLA_STAGE_REVISION))
    _require_all_pass("landmark battery (r7)",
                      base_data.validate_landmarks(body7, landmarks, sym7))
    layout7 = skeleton_fit.fit_skeleton(body7, landmarks)
    _require(layout7 == layout,
             "skeleton fit drifted through the axilla chain — STOP "
             "(the axilla stages must keep the fit BIT-identical)")

    # ---- the r7 provenance -------------------------------------------
    prov7 = dict(provenance)
    prov7["geometry_revision"] = AXILLA_STAGE_REVISION
    canonical7 = dict(canonical)
    canonical7.update({
        "vert_count": len(verts7),
        "face_count": len(faces7),
        "loop_count": sum(len(f) for f in faces7),
        "triangle_count": base_data.EXPECTATIONS[AXILLA_STAGE_REVISION]["triangles"],
        "topology_hash": base_data.R7_TOPOLOGY_HASH,
        "canonical_mesh_hash": base_data.canonical_mesh_hash(body7),
        "uv_hash": base_data.uv_hash(body7),
        "symmetry_map_hash": base_data.symmetry_map_hash(sym7),
        "landmark_hash": base_data.landmark_hash(landmarks),
    })
    prov7["canonical"] = canonical7
    prov7["axilla_promotion"] = {
        "revision": AXILLA_STAGE_REVISION,
        "approval": AXILLA_APPROVAL,
        "chain": [
            "m1a-r6 stage (byte-frozen at data/production_base/history/"
            "m1a-r6/, re-derived and byte-verified by this promotion)",
            f"axilla fold-ring insertion "
            f"({axilla_topology.AXILLA_TOPOLOGY_VERSION}, host)",
            f"axilla rest reserve candidate {APPROVED_AXILLA_CANDIDATE!r} "
            f"({axilla_anatomy.AXILLA_ANATOMY_VERSION}, scoop "
            f"{axilla_anatomy.CANDIDATES[APPROVED_AXILLA_CANDIDATE]} m, host)",
        ],
        "band_fractions": [list(bf) for bf in axilla_topology.BAND_FRACTIONS],
        "added": {"verts": axilla_topology.EXPECTED_NEW_VERTS,
                  "faces": axilla_topology.EXPECTED_NEW_FACES,
                  "triangles": 2 * axilla_topology.EXPECTED_NEW_FACES},
        "axilla_weight_profile": weights3.CANONICAL_AXILLA_PROFILE,
        "mask_safety_note": "the 10 mm reserve is the measured mask-safe "
                            "limit (an 11 mm scoop perturbs the armpit "
                            "geodesic field enough to flip hand mask cuts "
                            "— guard-tested)",
        "skeleton_fit": "BIT-identical through the axilla chain (no "
                        "landmark vertex displaced)",
        "previous": {
            "revision": KNEE_STAGE_REVISION,
            "canonical_mesh_hash": canonical["canonical_mesh_hash"],
            "symmetry_map_hash": canonical["symmetry_map_hash"],
            "uv_hash": canonical["uv_hash"],
            "topology_hash": canonical["topology_hash"],
            "stage_archive": "history/m1a-r6/",
            "note": "the r6 stage remains reproducible: this promotion "
                    "re-derives it from the r4 stage and byte-verifies "
                    "against the archive on every run",
        },
    }

    # ---- gate: the derived r7 stage matches the archive byte-for-byte
    r7_docs = {"base_body.json": body7, "symmetry_map.json": sym7,
               "provenance.json": prov7}
    for name, doc in r7_docs.items():
        archived = (base_data.R7_STAGE_DIR / name).read_bytes()
        derived = base_data.canonical_json_bytes(doc) + b"\n"
        _require(derived == archived,
                 f"derived r7 stage {name} does not match the archive — STOP")

    # ---- m1b-r8: the GATE-M1B-TOPO face repair -----------------------
    # (7 pinned partial loops + 4 pinned mirrored rotations + the
    # approved floor10 lip-roll respace; face_topology re-verifies the
    # measured patch and every surgery goal on every run)
    body8t, partner8, rec8 = face_topology.build_r8_topology(
        body7, landmarks, sym7)
    _require(rec8["new_verts"] == 21 and rec8["new_faces"] == 14,
             f"r8 budget drifted: +{rec8['new_verts']} verts / "
             f"+{rec8['new_faces']} faces (approved: +21 / +14)")
    _require(partner8[:len(verts7)] == sym7["partner"],
             "r8 symmetry-map extension is not append-only")
    body8, resp8 = face_anatomy.respace(
        body8t, partner8, landmarks,
        face_anatomy.CANDIDATES[APPROVED_FACE_CANDIDATE])
    _require(resp8["floor_reached"],
             "approved lip-roll floor not reached")
    sym8 = face_topology.extended_symmetry(sym7, partner8)
    verts8 = [tuple(v) for v in body8["verts"]]
    faces8 = [tuple(f) for f in body8["faces"]]
    _require_all_pass("extended symmetry proof (r8)",
                      symmetry.verify_symmetry_map(verts8, faces8,
                                                   partner8))
    _require_all_pass("r8 stage body battery",
                      base_data.validate_base_body(
                          body8, sym8, revision=FACE_STAGE_REVISION))
    _require_all_pass("landmark battery (r8)",
                      base_data.validate_landmarks(body8, landmarks, sym8))
    layout8 = skeleton_fit.fit_skeleton(body8, landmarks)
    _require(layout8 == layout,
             "skeleton fit drifted through the face chain — STOP "
             "(no landmark vertex may move)")

    # every ratified Factory production standard + the structural
    # viseme substrate must hold on the promoted body
    audit8 = face_audit.audit(body8, landmarks)
    _require(audit8["failed_standards"] == [],
             "ratified standards fail on the r8 body: "
             + ", ".join(audit8["failed_standards"]))
    probes8 = face_probes.run_probes(body8, landmarks, audit8)
    probes8.pop("_payloads")
    _require(all(r["supported_now"] for r in probes8["viseme_table"]),
             "15/15 structural viseme support lost on the r8 body")
    _require(all(p["structural_flips"] == 0
                 for p in probes8["probes"].values()),
             "structural probe flips on the r8 body")

    # ---- r8 stage weights (weights3-2.3.0 replay over r8) ------------
    result8 = weights3.generate(
        body8, landmarks, sym8, overrides,
        knee_profile=weights3.CANONICAL_KNEE_PROFILE,
        axilla_profile=weights3.CANONICAL_AXILLA_PROFILE,
        version=FACE_STAGE_WEIGHTS_VERSION)
    _require_all_pass("r8 weights contract battery",
                      weights3.validate_weights(body8, sym8,
                                                result8["weights_doc"]))
    _require_all_pass("r8 weight provenance battery",
                      weights3.validate_provenance(result8["provenance_doc"],
                                                   result8["weights_doc"]))

    # ---- the r8 provenance -------------------------------------------
    prov8 = dict(prov7)
    prov8["geometry_revision"] = FACE_STAGE_REVISION
    canonical8 = dict(canonical7)
    canonical8.update({
        "vert_count": len(verts8),
        "face_count": len(faces8),
        "loop_count": sum(len(f) for f in faces8),
        "triangle_count": base_data.EXPECTATIONS[FACE_STAGE_REVISION]["triangles"],
        "topology_hash": base_data.R8_TOPOLOGY_HASH,
        "canonical_mesh_hash": base_data.canonical_mesh_hash(body8),
        "uv_hash": base_data.uv_hash(body8),
        "symmetry_map_hash": base_data.symmetry_map_hash(sym8),
        "landmark_hash": base_data.landmark_hash(landmarks),
    })
    prov8["canonical"] = canonical8
    prov8["face_promotion"] = {
        "revision": FACE_STAGE_REVISION,
        "approval": FACE_APPROVAL,
        "chain": [
            "m1a-r7 stage (byte-frozen at data/production_base/history/"
            "m1a-r7/, re-derived and byte-verified by this promotion)",
            f"7 partial edge loops converting all 14 mouth-zone "
            f"triangle faces to quads "
            f"({face_topology.FACE_TOPOLOGY_VERSION}, host, "
            "append-only, three loops self-mirrored)",
            "4 pinned mirrored commissure edge rotations (no vertex "
            "moved; brow transverse loop and lip-seam crease faces "
            "protected)",
            f"lip-roll respace candidate "
            f"{APPROVED_FACE_CANDIDATE!r} "
            f"({face_anatomy.FACE_ANATOMY_VERSION}, floor "
            f"{face_anatomy.CANDIDATES[APPROVED_FACE_CANDIDATE]} m, "
            "positions-only, margins frozen)",
        ],
        "added": {"verts": 21, "faces": 14, "triangles": 42},
        "triangle_note": "14 quad splits add 28 triangles; the 14 "
                         "tri->quad conversions add one more each "
                         "(the S1 pack note '+28' undercounted; "
                         "corrected in briefs/m1b-face.md)",
        "standards": "all 19 ratified Factory production standards "
                     "PASS on the promoted body (face-audit-1.1.0); "
                     "15/15 viseme families structurally supported "
                     "(substrate only)",
        "instrument_corrections": [
            "face-probes-1.1.0: linear pucker contraction + "
            "lens-closing jaw aperture (1.0.0 fields disclosed as "
            "instrument artifacts)",
            "face-audit-1.1.0: nasolabial flow samples DISTINCT "
            "loops across the full ratified 4-20 mm window (the S0 "
            "FAIL of that row was a sampling artifact)",
        ],
        "ear_root_triangles": "the six ear-root triangle faces remain "
                              "by ratified decision (outside the "
                              "deform-zone rule)",
        "skeleton_fit": "BIT-identical through the face chain (no "
                        "landmark vertex displaced)",
        "weights_note": "weights3-2.3.0: same generator rules over "
                        "the r8 topology; byte-identical outside the "
                        "mouth smoothing halo, <= 0.005 per-bone "
                        "redistribution inside it (measured)",
        "previous": {
            "revision": AXILLA_STAGE_REVISION,
            "canonical_mesh_hash": canonical7["canonical_mesh_hash"],
            "symmetry_map_hash": canonical7["symmetry_map_hash"],
            "uv_hash": canonical7["uv_hash"],
            "topology_hash": canonical7["topology_hash"],
            "stage_archive": "history/m1a-r7/",
            "note": "the r7 stage remains reproducible: this promotion "
                    "re-derives it from the r4 stage and byte-verifies "
                    "against the archive on every run",
        },
    }

    # ---- gate: the derived r8 stage matches the archive byte-for-byte
    # (geometry docs AND the replayed weights3-2.3.0 weights)
    r8_docs = {"base_body.json": body8, "symmetry_map.json": sym8,
               "provenance.json": prov8,
               "weights.json": result8["weights_doc"],
               "weight_provenance.json": result8["provenance_doc"]}
    for name, doc in r8_docs.items():
        archived = (base_data.R8_STAGE_DIR / name).read_bytes()
        derived = base_data.canonical_json_bytes(doc) + b"\n"
        _require(derived == archived,
                 f"derived r8 stage {name} does not match the archive — STOP")

    # ---- lb1-r9-body: the GATE-LB-TOPO body reinforcement ------------
    # (body_topology re-verifies the measured loop structure with STOP
    # checks and inserts the approved thigh/shin/waist-abdomen/
    # hip-glute rings; the result must equal the reviewed candidate
    # byte-for-byte)
    body9, partner9, record9 = body_topology.insert_body_loops(
        body8, sym8, landmarks)
    n8 = len(body8["verts"])
    _require(len(body9["verts"]) - n8 == body_topology.EXPECTED_NEW_VERTS,
             "body insertion vertex budget violated")
    _require(len(body9["faces"]) - len(body8["faces"])
             == body_topology.EXPECTED_NEW_FACES,
             "body insertion face budget violated")
    _require(all(tuple(body9["verts"][i]) == tuple(v)
                 for i, v in enumerate(body8["verts"])),
             "body append-only vertex contract violated")
    _require(partner9[:n8] == sym8["partner"],
             "body symmetry-map extension is not append-only")
    sym9 = body_topology.extended_symmetry(sym8, partner9)
    verts9 = [tuple(v) for v in body9["verts"]]
    faces9 = [tuple(f) for f in body9["faces"]]
    _require_all_pass("extended symmetry proof (r9)",
                      symmetry.verify_symmetry_map(verts9, faces9,
                                                   partner9))
    _require_all_pass("canonical r9 body battery",
                      base_data.validate_base_body(
                          body9, sym9, revision=PROMOTED_REVISION))
    _require_all_pass("landmark battery (r9)",
                      base_data.validate_landmarks(body9, landmarks,
                                                   sym9))
    layout9 = skeleton_fit.fit_skeleton(body9, landmarks)
    _require(layout9 == layout,
             "skeleton fit drifted through the body chain — STOP "
             "(no landmark vertex may move)")

    # the promoted body must be BYTE-identical to the candidate Gary
    # reviewed at GATE-LB-TOPO (commit 01b4111)
    _require(base_data.canonical_mesh_hash(body9)
             == body_topology.R9_MESH_HASH,
             "promoted body mesh differs from the reviewed candidate — STOP")
    _require(base_data.uv_hash(body9) == body_topology.R9_UV_HASH,
             "promoted body UV differs from the reviewed candidate — STOP")
    _require(base_data.symmetry_map_hash(sym9)
             == body_topology.R9_SYMMETRY_HASH,
             "promoted symmetry map differs from the reviewed candidate — STOP")

    # every ratified Factory face standard + the structural viseme
    # substrate must hold on the promoted body (the face is untouched
    # by the body-only reinforcement — proven, not assumed)
    audit9 = face_audit.audit(body9, landmarks)
    _require(audit9["failed_standards"] == [],
             "ratified standards fail on the r9 body: "
             + ", ".join(audit9["failed_standards"]))
    probes9 = face_probes.run_probes(body9, landmarks, audit9)
    probes9.pop("_payloads")
    _require(all(r["supported_now"] for r in probes9["viseme_table"]),
             "15/15 structural viseme support lost on the r9 body")
    _require(all(p["structural_flips"] == 0
                 for p in probes9["probes"].values()),
             "structural probe flips on the r9 body")

    # ---- canonical weights (weights3-2.4.0 over the r9 topology) -----
    result = weights3.generate(
        body9, landmarks, sym9, overrides,
        knee_profile=weights3.CANONICAL_KNEE_PROFILE,
        axilla_profile=weights3.CANONICAL_AXILLA_PROFILE)
    _require(result["weights_doc"]["version"] == "weights3-2.4.0",
             "canonical weights are not the weights3-2.4.0 version event")
    _require_all_pass("weights contract battery",
                      weights3.validate_weights(body9, sym9,
                                                result["weights_doc"]))
    _require_all_pass("weight provenance battery",
                      weights3.validate_provenance(result["provenance_doc"],
                                                   result["weights_doc"]))

    # ---- the r9 provenance -------------------------------------------
    prov9 = dict(prov8)
    prov9["geometry_revision"] = PROMOTED_REVISION
    canonical9 = dict(canonical8)
    canonical9.update({
        "vert_count": len(verts9),
        "face_count": len(faces9),
        "loop_count": sum(len(f) for f in faces9),
        "triangle_count": base_data.EXPECTATIONS[PROMOTED_REVISION]["triangles"],
        "topology_hash": base_data.R9_TOPOLOGY_HASH,
        "canonical_mesh_hash": base_data.canonical_mesh_hash(body9),
        "uv_hash": base_data.uv_hash(body9),
        "symmetry_map_hash": base_data.symmetry_map_hash(sym9),
        "landmark_hash": base_data.landmark_hash(landmarks),
    })
    prov9["canonical"] = canonical9
    prov9["body_promotion"] = {
        "revision": PROMOTED_REVISION,
        "approval": body_topology.BODY_APPROVAL,
        "chain": [
            "m1b-r8 stage (byte-frozen at data/production_base/history/"
            "m1b-r8/ together with its era's weights, calibration and "
            "landmark artifacts; re-derived from the r4 stage and "
            "byte-verified against the archive — weights included — "
            "on every run)",
            f"LB-1B0 body reinforcement "
            f"({body_topology.BODY_TOPOLOGY_VERSION}, host): thigh "
            "+4 rings/side, shin +2 rings/side, waist/abdomen "
            "+3 rings, hip/glute +1 ring",
        ],
        "insertion_regions": list(body_topology.INSERTION_REGIONS),
        "insertion_record": record9,
        "added": {"verts": body_topology.EXPECTED_NEW_VERTS,
                  "faces": body_topology.EXPECTED_NEW_FACES,
                  "triangles": 2 * body_topology.EXPECTED_NEW_FACES},
        "reviewed_candidate": {
            "commit": body_topology.BODY_APPROVAL["reviewed_commit"],
            "topology_hash": base_data.R9_TOPOLOGY_HASH,
            "canonical_mesh_hash": body_topology.R9_MESH_HASH,
            "uv_hash": body_topology.R9_UV_HASH,
            "symmetry_map_hash": body_topology.R9_SYMMETRY_HASH,
            "note": "the promoted body is byte-verified against these "
                    "reviewed hashes on every promotion run",
        },
        "instrument_correction": (
            "LB-1A's axial-projection station clustering chain-merged "
            "tilted rings into phantom sparse stations (the '69 mm "
            "upper-arm belly' and '81 mm shin band'); the loop-walk "
            "instrument (body_topology.station_report) is the "
            "corrected measurement — the upper arm needed NO rings "
            "(real pitch 17.6-19.2 mm) while the thigh/torso "
            "deficiencies were confirmed real"),
        "landmarks_note": "body-landmarks-1.1.0 minted (10 sets adapt "
                          "into the inserted rings; the 1.0.0 "
                          "artifact is archived byte-exact and "
                          "reproducible from the r8 stage); face "
                          "landmarks re-issued as landmarks-2.0.1 "
                          "with byte-identical sets; T-pose "
                          "calibration re-issued with byte-identical "
                          "rotations (input pins only)",
        "weights_note": "weights3-2.4.0: same generator rules over "
                        "the r9 topology; hands/feet/head/interface/"
                        "arms byte-identical on original vertices; "
                        "smoothing-halo redistribution torso "
                        "<= 0.077, legs <= 0.0095, knee zone "
                        "<= 0.002 per bone (measured)",
        "skeleton_fit": "BIT-identical through the body chain (no "
                        "landmark vertex displaced)",
        "previous": {
            "revision": FACE_STAGE_REVISION,
            "canonical_mesh_hash": canonical8["canonical_mesh_hash"],
            "symmetry_map_hash": canonical8["symmetry_map_hash"],
            "uv_hash": canonical8["uv_hash"],
            "topology_hash": canonical8["topology_hash"],
            "stage_archive": "history/m1b-r8/",
            "note": "the r8 stage remains reproducible: this promotion "
                    "re-derives it from the r4 stage and byte-verifies "
                    "against the archive on every run",
        },
    }

    return {
        "base_body": body9,
        "symmetry_map": sym9,
        "provenance": prov9,
        "weights": result["weights_doc"],
        "weight_provenance": result["provenance_doc"],
    }
