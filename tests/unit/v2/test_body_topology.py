"""LB-1B0 — the lb1-r9-body reinforcement (GATE-LB-TOPO APPROVED,
promoted to canonical).

Replays the reviewed candidate derivation from the ARCHIVED m1b-r8
stage and proves the full contract on the host: pinned insertion
budget and byte-frozen reviewed hashes, append-only vertex/symmetry/
UV contracts, the complete body/symmetry/landmark batteries, BIT
-identical skelfit, byte-identity of every protected region (face/
head, neck interface, r6 knee, r7 axilla, hands, feet — the arms carry
NO insertion at all), regenerated-weights batteries with measured
drift confinement vs the archived r8 weights, the r6 knee hinge + r7
axilla web weight contracts, byte-identical T-pose calibration
rotations, and the body-landmarks-1.1.0 production derivative (the
frozen 1.0.0 artifact is archived and never rewritten).

Post-promotion the replay is also THE promotion proof: its outputs
must be byte-identical to the committed canonical artifacts.
"""

from __future__ import annotations

import json
import math

import pytest

from builder.v2 import (
    base_data,
    body_audit,
    body_landmarks,
    body_topology,
    deform_checks,
    face_audit,
    skeleton_fit,
    symmetry,
    tpose_calibration,
    weights3,
)

N8 = 10867  # canonical r8 vertex count (frozen)


@pytest.fixture(scope="module")
def canon():
    """The ARCHIVED m1b-r8 stage — the reinforcement's frozen input."""
    base = base_data.load_base_body(base_data.R8_STAGE_DIR)
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map(base_data.R8_STAGE_DIR)
    return base, landmarks, sym


@pytest.fixture(scope="module")
def docs():
    return body_topology.candidate_documents()


@pytest.fixture(scope="module")
def committed_weights():
    """The ARCHIVED r8-era weights (the drift baseline)."""
    return json.loads(
        (base_data.R8_STAGE_DIR / "weights.json")
        .read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def regions8(canon):
    base, landmarks, _ = canon
    return body_audit.body_regions(base, landmarks)


def _all_pass(checks):
    return [c["name"] for c in checks if not c["ok"]]


def _c(verts, landmarks, name):
    return face_audit.centroid_fsum(verts, landmarks["sets"][name])


def _seg_t(verts, v, a, b):
    ax = tuple(b[k] - a[k] for k in range(3))
    ln2 = sum(x * x for x in ax)
    return sum((verts[v][k] - a[k]) * ax[k] for k in range(3)) / ln2


# ---------------------------------------------------------------------------
# Budget, identity, determinism
# ---------------------------------------------------------------------------


def test_budget_and_pinned_identity(canon, docs):
    base, _, _ = canon
    body9 = docs["base_body"]
    expect = base_data.EXPECTATIONS[body_topology.CANDIDATE_REVISION]
    faces = [tuple(f) for f in body9["faces"]]
    assert len(body9["verts"]) == expect["verts"] == N8 + 344
    assert len(faces) == expect["faces"] == len(base["faces"]) + 344
    assert sum(len(f) for f in faces) == expect["loops"]
    quads = sum(1 for f in faces if len(f) == 4)
    tris = sum(1 for f in faces if len(f) == 3)
    assert quads == expect["quads"] and tris == expect["tris_faces"]
    assert base_data.canonical_mesh_hash(body9) == body_topology.R9_MESH_HASH
    assert base_data.uv_hash(body9) == body_topology.R9_UV_HASH
    assert base_data.symmetry_map_hash(docs["symmetry_map"]) \
        == body_topology.R9_SYMMETRY_HASH
    assert docs["record"]["added"] == {"verts": 344, "faces": 344,
                                       "triangles": 688}


def test_double_run_byte_identity(canon, docs):
    base, landmarks, sym = canon
    again, partner, _ = body_topology.insert_body_loops(
        base, sym, landmarks)
    assert base_data.canonical_json_bytes(again) \
        == base_data.canonical_json_bytes(docs["base_body"])
    assert partner == docs["symmetry_map"]["partner"]


def test_append_only_contracts(canon, docs):
    base, landmarks, sym = canon
    body9 = docs["base_body"]
    assert [tuple(v) for v in body9["verts"][:N8]] \
        == [tuple(v) for v in base["verts"]]
    assert docs["symmetry_map"]["partner"][:N8] == sym["partner"]
    # the frozen v1 landmark contract is untouched and fully valid on
    # the candidate (all indices reference original vertices)
    assert all(i < N8 for s in landmarks["sets"].values() for i in s)
    assert _all_pass(base_data.validate_landmarks(
        body9, landmarks, docs["symmetry_map"])) == []


def test_full_body_battery_and_symmetry_proof(docs):
    body9 = docs["base_body"]
    sym9 = docs["symmetry_map"]
    assert _all_pass(base_data.validate_base_body(
        body9, sym9, revision=body_topology.CANDIDATE_REVISION)) == []
    verts = [tuple(v) for v in body9["verts"]]
    faces = [tuple(f) for f in body9["faces"]]
    assert _all_pass(symmetry.verify_symmetry_map(
        verts, faces, sym9["partner"])) == []


def test_uv_migration_contract(canon, docs):
    base, _, _ = canon
    body9 = docs["base_body"]
    n_faces8 = len(base["faces"])

    def per_face_uvs(doc):
        flat = doc["uv"]["uvs"]
        out = []
        cursor = 0
        for face in doc["faces"]:
            out.append([tuple(u) for u in flat[cursor:cursor + len(face)]])
            cursor += len(face)
        return out

    uv8 = per_face_uvs(base)
    uv9 = per_face_uvs(body9)
    changed = [fi for fi in range(n_faces8)
               if list(body9["faces"][fi]) != list(base["faces"][fi])]
    assert len(changed) == 344
    for fi in range(n_faces8):
        if fi in set(changed):
            # the rewritten lower half keeps its original lo edge and
            # those two corners' UVs byte-identical
            old_face, new_face = base["faces"][fi], body9["faces"][fi]
            assert new_face[0] in old_face and new_face[1] in old_face
            assert uv9[fi][0] == uv8[fi][old_face.index(new_face[0])]
            assert uv9[fi][1] == uv8[fi][old_face.index(new_face[1])]
        else:
            assert uv9[fi] == uv8[fi]


# ---------------------------------------------------------------------------
# Protected regions
# ---------------------------------------------------------------------------


def _incident_faces(doc):
    out: dict[int, list] = {}
    for face in doc["faces"]:
        t = tuple(face)
        for v in t:
            out.setdefault(v, []).append(t)
    return out


def test_protected_regions_byte_identical(canon, docs, regions8):
    """Face/head, neck interface, r6 knee, r7 axilla, hands, feet, and
    the ENTIRE arm components: positions identical (append-only) and
    every incident face byte-identical."""
    base, landmarks, _ = canon
    body9 = docs["base_body"]
    verts8 = [tuple(v) for v in base["verts"]]

    inc8 = _incident_faces(base)
    inc9 = _incident_faces(body9)

    arm_all = set(regions8["components"]["arm.L"]) \
        | set(regions8["components"]["arm.R"])
    protected = {
        "head": set(regions8["head_verts"]),
        "neck_interface_ring": set(regions8["neck_interface"]["ring"]),
        "arms_incl_r7_axilla_and_hands": arm_all,
        "feet": {i for i in range(N8) if verts8[i][2] < 0.12},
        "r6_knee_zone": {i for i in range(N8)
                         if 0.38 < verts8[i][2] < 0.53
                         and abs(verts8[i][0]) > 0.02},
    }
    for name, vset in protected.items():
        assert vset, name
        for v in sorted(vset):
            assert sorted(inc8[v]) == sorted(inc9[v]), (name, v)


def test_skelfit_bit_identical(canon, docs):
    base, landmarks, _ = canon
    layout8 = skeleton_fit.fit_skeleton(base, landmarks)
    layout9 = skeleton_fit.fit_skeleton(docs["base_body"], landmarks)
    assert layout9 == layout8
    assert docs["layout"] == layout8
    assert _all_pass(skeleton_fit.validate_fit(
        docs["base_body"], layout9)) == []


# ---------------------------------------------------------------------------
# Insertion placement + achieved density
# ---------------------------------------------------------------------------


def test_insertion_record_matches_the_pinned_plan(docs):
    rec = docs["record"]
    by_name = {r["name"]: r for r in rec["regions"]}
    assert set(by_name) == {"thigh", "shin", "waist_abdomen",
                            "hip_glute"}
    assert len(by_name["thigh"]["bands"]) == 4
    assert len(by_name["shin"]["bands"]) == 2
    assert len(by_name["waist_abdomen"]["bands"]) == 3
    assert len(by_name["hip_glute"]["bands"]) == 1
    # per-side ring counts: thigh 4, shin 2; torso rings are single
    assert sum(b["rings_inserted"]
               for b in by_name["thigh"]["bands"]) == 8
    assert sum(b["rings_inserted"]
               for b in by_name["shin"]["bands"]) == 4
    assert sum(b["rings_inserted"]
               for b in by_name["waist_abdomen"]["bands"]) == 3
    assert sum(b["rings_inserted"]
               for b in by_name["hip_glute"]["bands"]) == 1
    # measured pre-insertion band spans (the real deficiency)
    thigh_spans = [b["band_span_mm"] for b in by_name["thigh"]["bands"]]
    assert all(33.0 <= s <= 35.0 for s in thigh_spans), thigh_spans
    shin_spans = [b["band_span_mm"] for b in by_name["shin"]["bands"]]
    assert all(26.0 <= s <= 27.0 for s in shin_spans), shin_spans


def test_achieved_station_spacing(canon, docs):
    """The corrected loop-walk instrument: reinforced bands halve; the
    no-insert regions (upper arm, forearm) prove the LB-1A projection
    artifact — their real loop pitch already meets the target."""
    base, landmarks, _ = canon
    before = body_topology.station_report(base, landmarks, "r8")
    after = body_topology.station_report(docs["base_body"], landmarks,
                                         "candidate")

    def gaps(report, region, lo, hi):
        rows = report["regions"][region]
        return [r["gap_mm"] for r in rows
                if "gap_mm" in r and lo <= r["mean_s"] < hi]

    # thigh reinforced span: 33-35 mm bands -> <= 17.5 mm
    assert max(gaps(before, "thigh", 0.41, 0.79)) > 33.0
    assert max(gaps(after, "thigh", 0.41, 0.79)) <= 17.5
    # shin reinforced bands
    assert max(gaps(before, "shin", 0.31, 0.455)) > 26.0
    assert max(gaps(after, "shin", 0.31, 0.455)) <= 13.5
    # torso abdomen (mean-z walk), the three reinforced bands only —
    # the ~21.5 mm lower-chest band above them is a recorded no-insert
    tg_before = gaps(before, "torso_abdomen", 0.985, 1.075)
    tg_after = gaps(after, "torso_abdomen", 0.985, 1.075)
    assert max(tg_before) > 24.0
    assert max(tg_after) <= 16.0
    # glute band halves
    assert max(gaps(before, "torso_glute", 0.83, 0.86)) > 30.0
    assert max(gaps(after, "torso_glute", 0.83, 0.86)) <= 16.0
    # the disclosed no-insert evidence: real upper-arm loop pitch
    ua = gaps(before, "upperarm", 0.33, 0.95)
    assert ua and max(ua) <= 20.5, ua


# ---------------------------------------------------------------------------
# Candidate weights
# ---------------------------------------------------------------------------


def test_candidate_weight_batteries(docs):
    assert _all_pass(weights3.validate_weights(
        docs["base_body"], docs["symmetry_map"], docs["weights"])) == []
    assert _all_pass(weights3.validate_provenance(
        docs["weight_provenance"], docs["weights"])) == []
    # the promotion minted the weights3-2.4.0 production version
    # (the same generator rules over the r9 topology)
    assert docs["weights"]["version"] == weights3.WEIGHTS_VERSION \
        == "weights3-2.4.0"


def test_weight_drift_confinement(canon, docs, committed_weights,
                                  regions8):
    """Regeneration drift stays inside the smoothing halo of the
    inserted rings: hands, feet, head, neck interface and the whole
    arm components are byte-identical; torso/leg drift is bounded; the
    knee zone sees <= 0.002 (the hinge contract test re-proves the
    designed transition)."""
    base, landmarks, _ = canon
    verts8 = [tuple(v) for v in base["verts"]]
    old = committed_weights["weights"]
    new = docs["weights"]["weights"]

    arm_all = set(regions8["components"]["arm.L"]) \
        | set(regions8["components"]["arm.R"])
    head = set(regions8["head_verts"])
    iface = set(regions8["neck_interface"]["ring"])
    torso = set(regions8["components"]["torso"])
    legs = set(regions8["components"]["leg.L"]) \
        | set(regions8["components"]["leg.R"])

    def delta(i):
        bones = set(old[i]) | set(new[i])
        return max(abs(old[i].get(b, 0.0) - new[i].get(b, 0.0))
                   for b in bones)

    drifted = [i for i in range(N8) if old[i] != new[i]]
    assert drifted, "regeneration is expected to move the halo"
    assert not [i for i in drifted if i in arm_all]
    assert not [i for i in drifted if i in head or i in iface]
    assert not [i for i in drifted if verts8[i][2] < 0.12]  # feet
    assert max(delta(i) for i in drifted if i in torso) <= 0.077
    assert max(delta(i) for i in drifted if i in legs) <= 0.0095
    knee = [i for i in drifted if 0.38 < verts8[i][2] < 0.53]
    assert max((delta(i) for i in knee), default=0.0) <= 0.002


def test_knee_hinge_contract_on_candidate(canon, docs):
    """The r6-plate designed hinge holds on the candidate: anterior
    UpperLeg 0.8->0.2 stays a tight transition and the patellar front
    stays UpperLeg-dominant (the pre-R2 falloff measured 114 mm)."""
    body9 = docs["base_body"]
    weights = docs["weights"]["weights"]
    layout = docs["layout"]
    pivot = layout["bones"]["LowerLeg.L"]["head"]
    rows = []
    for i, v in enumerate(body9["verts"]):
        x, y, z = v
        if abs(x - pivot[0]) < 0.03 and 0.30 <= z <= 0.65 and y < pivot[1]:
            rows.append((z, weights[i].get("UpperLeg.L", 0.0)))
    rows.sort(reverse=True)
    z80 = z20 = None
    for z, ul in rows:
        if ul >= 0.8:
            z80 = z
        if ul >= 0.2:
            z20 = z
    assert (z80 - z20) * 1000.0 <= 60.0
    anterior, posterior = [], []
    for i, v in enumerate(body9["verts"]):
        x, y, z = v
        if abs(x - pivot[0]) < 0.04 \
                and pivot[2] - 0.02 <= z <= pivot[2] + 0.015:
            ul = weights[i].get("UpperLeg.L", 0.0)
            if y < pivot[1] - 0.03:
                anterior.append(ul)
            elif y > pivot[1] + 0.02:
                posterior.append(ul)
    assert anterior and posterior
    assert min(anterior) >= 0.50
    assert max(posterior) <= 0.50


def test_axilla_web_contract_on_candidate(docs):
    """The r7 web regression baseline holds with candidate weights on
    the candidate body in the calibrated T-pose, mirror-consistently
    (frozen baseline: the rejected r6 membrane, 57.3 mm)."""
    body9 = docs["base_body"]
    layout = docs["layout"]
    cal = tpose_calibration.load_calibration()
    rot = tpose_calibration.pose_rotations(cal)
    verts = [tuple(v) for v in body9["verts"]]
    faces = [tuple(f) for f in body9["faces"]]
    d = deform_checks.skin_vertices(
        verts, docs["weights"]["weights"],
        deform_checks.pose_bone_matrices(layout, rot))
    web = deform_checks.axilla_web_metric(verts, d, faces, layout)
    assert web["samples"] > 0
    assert web["max_web_m"] < 0.0573 - 0.002
    web_r = deform_checks.axilla_web_metric(verts, d, faces, layout,
                                            ".R")
    assert web_r["max_web_m"] == pytest.approx(web["max_web_m"],
                                               abs=1e-9)


# ---------------------------------------------------------------------------
# Calibration, landmark derivative, provenance
# ---------------------------------------------------------------------------


def test_tpose_calibration_byte_identical_rotations(canon, docs):
    committed = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "calibration.json")
        .read_text(encoding="utf-8"))
    rotations9 = tpose_calibration.compute_calibration(docs["layout"])
    assert rotations9 == committed["rotations"]
    checks = tpose_calibration.validate_calibration(
        docs["base_body"], docs["symmetry_map"], docs["layout"],
        docs["weights"]["weights"], {"rotations": rotations9})
    assert _all_pass(checks) == []


# the ten sets that legitimately adapt on the candidate: their bands /
# slabs now contain inserted ring vertices (measured, disclosed)
ADAPTED_SETS = (
    "abdomen_midline", "calf_belly.L", "calf_belly.R", "chest_lower",
    "glute.L", "glute.R", "ribcage_side.L", "ribcage_side.R",
    "waist_side.L", "waist_side.R",
)


def test_body_landmarks_production_and_frozen_history(canon, docs):
    base, landmarks, sym = canon
    # the frozen 1.0.0 artifact is archived byte-exact and stays
    # reproducible from the archived stage with explicit arguments
    archived = (base_data.R8_STAGE_DIR
                / body_landmarks.BODY_LANDMARKS_FILE).read_bytes()
    regen = body_landmarks.generate(
        base, landmarks, sym,
        version="body-landmarks-1.0.0", revision="m1b-r8-face",
        topology_hash=base_data.R8_TOPOLOGY_HASH)
    assert base_data.canonical_json_bytes(regen) + b"\n" == archived

    # the production 1.1.0 artifact regenerates from the promoted
    # canonical with default arguments
    prod = (base_data.PRODUCTION_BASE_DIR
            / body_landmarks.BODY_LANDMARKS_FILE).read_bytes()
    regen_new = body_landmarks.generate(
        docs["base_body"], landmarks, docs["symmetry_map"])
    assert base_data.canonical_json_bytes(regen_new) + b"\n" == prod
    doc = json.loads(prod)
    assert doc["version"] == "body-landmarks-1.1.0"
    assert doc["inputs"]["geometry_revision"] == "lb1-r9-body"
    assert doc["inputs"]["topology_hash"] == base_data.R9_TOPOLOGY_HASH
    assert _all_pass(body_landmarks.validate_body_landmarks(
        doc, docs["base_body"], landmarks, docs["symmetry_map"])) == []
    old = json.loads(archived)
    diffs = sorted(n for n in old["sets"]
                   if old["sets"][n] != doc["sets"][n])
    assert diffs == sorted(ADAPTED_SETS)
    # the LB-2 weld contract: interface ring + positions identical
    fr_old = old["derived_frames"]["neck_interface"]
    fr_new = doc["derived_frames"]["neck_interface"]
    assert fr_new["ring_indices"] == fr_old["ring_indices"]
    assert fr_new["positions"] == fr_old["positions"]
    assert fr_new["ring_ordered"] == fr_old["ring_ordered"]


def test_face_landmarks_reissued_sets_identical(canon, docs):
    """The historical 2.0.0 face-landmark artifact is archived
    byte-exact; the production 2.0.1 re-issue carries byte-identical
    sets/classification/virtual points (only the version string and
    the input pins change) and its sets reference only original
    vertices, whose positions are byte-identical on the promoted
    body."""
    base, _, _ = canon
    old = json.loads(
        (base_data.R8_STAGE_DIR / "face_landmarks.json")
        .read_text(encoding="utf-8"))
    new = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "face_landmarks.json")
        .read_text(encoding="utf-8"))
    assert old["version"] == "landmarks-2.0.0"
    assert new["version"] == "landmarks-2.0.1"
    assert new["sets"] == old["sets"]
    assert new["classification"] == old["classification"]
    assert new["virtual"] == old["virtual"]
    assert new["inputs"]["geometry_revision"] == "lb1-r9-body"
    assert new["inputs"]["topology_hash"] == base_data.R9_TOPOLOGY_HASH
    body9 = docs["base_body"]
    for name, idx in new["sets"].items():
        assert all(i < N8 for i in idx), name
        for i in idx:
            assert tuple(body9["verts"][i]) == tuple(base["verts"][i])


def test_promotion_provenance_and_replay_identity(canon, docs):
    """The committed canonical artifacts ARE the replayed derivation
    byte-for-byte, and the promotion record carries the approval +
    the explicit insertion-region record."""
    base, _, _ = canon
    prov = base_data.load_provenance()
    assert base_data.CANONICAL_REVISION == "lb1-r9-body"
    assert prov["geometry_revision"] == "lb1-r9-body"
    bp = prov["body_promotion"]
    assert bp["approval"] == body_topology.BODY_APPROVAL
    assert bp["approval"]["reviewed_commit"] == "01b4111"
    assert bp["insertion_regions"] == ["thigh", "shin",
                                       "waist_abdomen", "hip_glute"]
    assert bp["reviewed_candidate"]["canonical_mesh_hash"] \
        == body_topology.R9_MESH_HASH
    assert bp["previous"]["revision"] == "m1b-r8-face"
    assert bp["previous"]["canonical_mesh_hash"] \
        == base_data.canonical_mesh_hash(base)
    assert bp["previous"]["stage_archive"] == "history/m1b-r8/"
    # replay identity: candidate docs == committed canonical bytes
    for name, doc in (("base_body.json", docs["base_body"]),
                      ("symmetry_map.json", docs["symmetry_map"]),
                      ("weights.json", docs["weights"]),
                      ("weight_provenance.json",
                       docs["weight_provenance"])):
        committed = (base_data.PRODUCTION_BASE_DIR / name).read_bytes()
        assert base_data.canonical_json_bytes(doc) + b"\n" \
            == committed, name
    canonical_body = base_data.load_base_body()
    assert base_data.canonical_mesh_hash(canonical_body) \
        == body_topology.R9_MESH_HASH
    assert prov["canonical"]["topology_hash"] == base_data.R9_TOPOLOGY_HASH


def test_r8_archive_is_byte_frozen_history(canon):
    """The complete r8-era production revision is archived: the stage
    docs replay byte-identically inside promote() (test_promotion),
    and the archived artifacts carry the r8-era versions."""
    base, _, _ = canon
    assert len(base["verts"]) == N8
    prov8 = json.loads((base_data.R8_STAGE_DIR / "provenance.json")
                       .read_text(encoding="utf-8"))
    assert prov8["geometry_revision"] == "m1b-r8-face"
    assert base_data.canonical_mesh_hash(base) \
        == prov8["canonical"]["canonical_mesh_hash"]
    w8 = json.loads((base_data.R8_STAGE_DIR / "weights.json")
                    .read_text(encoding="utf-8"))
    assert w8["version"] == "weights3-2.3.0"
    bl8 = json.loads((base_data.R8_STAGE_DIR / "body_landmarks.json")
                     .read_text(encoding="utf-8"))
    assert bl8["version"] == "body-landmarks-1.0.0"
    cal8 = json.loads((base_data.R8_STAGE_DIR / "calibration.json")
                      .read_text(encoding="utf-8"))
    cal9 = json.loads((base_data.PRODUCTION_BASE_DIR / "calibration.json")
                      .read_text(encoding="utf-8"))
    assert cal9["rotations"] == cal8["rotations"]
