"""M1B-S3-C battery: the anchor-identity candidate presets.

Proves: all nine candidates are pure parameter vectors (validated
fields/ranges, design rules respected); every candidate passes the
COMPLETE face-morphology safety battery; generation is
byte-deterministic; the descriptor/separation evidence computes with
the PROPOSED floors reported (not ratified) and the machine
eliminator limited to obvious collapse; the provisional macros are
pure resolution with PENDING status; canonical stays untouched.
"""

from __future__ import annotations

import pytest

from builder.v2 import (
    base_data,
    face_landmarks,
    face_morphology,
    face_presets,
)


@pytest.fixture(scope="module")
def base():
    return base_data.load_base_body()


@pytest.fixture(scope="module")
def landmarks_v1():
    return base_data.load_landmarks()


@pytest.fixture(scope="module")
def sym():
    return base_data.load_symmetry_map()


@pytest.fixture(scope="module")
def face_doc():
    return face_landmarks.load_face_landmarks()


@pytest.fixture(scope="module")
def ctx(base, landmarks_v1, face_doc, sym):
    return face_morphology.build_context(base, landmarks_v1, face_doc,
                                         sym)


@pytest.fixture(scope="module")
def evaluation(base, landmarks_v1, face_doc, sym, ctx):
    return face_presets.evaluate_all(base, landmarks_v1, face_doc,
                                     sym, ctx=ctx)


# ---------------------------------------------------------------------------
# Pure-data contract (no geometry anywhere in the preset layer)
# ---------------------------------------------------------------------------


# The GATE-M1B-ANCHORS reviewed candidate mesh hashes, captured at
# the reviewed commit (7743900) with a clean tree BEFORE the pinning
# edit: the approved macros must regenerate these bytes exactly.
APPROVED_ANCHOR_HASHES = {
    "fem_b": "4535ce08541c3a39b0c8b42a881ae085d03555cfccb125811933f4a51ccba8d5",
    "masc_b": "500d8468eacbb9fce025c3f7e08afadbf60e15472482cb92d921ae623e807ca3",
    "andro_a": "b68269a93479ad272c17f7e1cd2eb828d367a8ccd093b930fc62a75db14b6dc2",
}


def test_version_and_status():
    assert face_presets.FACE_PRESETS_VERSION == "face-presets-1.0.0"
    assert "APPROVED" in face_presets.SELECTION_STATUS
    assert "GATE-M1B-ANCHORS" in face_presets.SELECTION_STATUS


def test_gate_approval_record():
    ap = face_presets.ANCHOR_APPROVAL
    assert ap["gate"] == "GATE-M1B-ANCHORS"
    assert ap["decision"] == "APPROVED"
    assert ap["reviewed_commit"] == "7743900"
    assert ap["reviewed_pack"] == "builds/_review/m1b-s3c-anchors/"
    assert ap["engine"] == "face-morphology-1.1.0"
    assert ap["selections"] == {"feminine": "fem_b",
                                "masculine": "masc_b",
                                "androgynous": "andro_a"}
    # the descriptor-standard follow-up is durably recorded
    assert "frontal + profile" in ap["descriptor_standard_followup"]
    assert "not ratified" in ap["descriptor_standard_followup"]


def test_approved_macros_resolve_to_the_selected_vectors():
    assert face_presets.APPROVED_MACROS == {
        "feminine": "fem_b", "masculine": "masc_b",
        "androgynous": "andro_a"}
    for family, target in face_presets.APPROVED_MACROS.items():
        assert (face_presets.resolve_macro(family)
                == face_presets.resolve(target)), family
    with pytest.raises(face_presets.PresetError):
        face_presets.resolve_macro("lord_beeruz")


def test_approved_anchors_regenerate_the_reviewed_bytes(landmarks_v1):
    """The approved macros produce meshes BYTE-identical to the
    reviewed S3-C candidates (hash-pinned at the reviewed commit).
    The reviewed hashes cover the full r8-substrate mesh, so the test
    replays the ARCHIVED m1b-r8 stage (the anchors are pure parameter
    vectors — on the promoted lb1-r9-body they apply the identical
    face displacements)."""
    from builder.v2 import face_landmarks
    base8 = base_data.load_base_body(base_data.R8_STAGE_DIR)
    sym8 = base_data.load_symmetry_map(base_data.R8_STAGE_DIR)
    face_doc8 = face_landmarks.load_face_landmarks(
        base_data.R8_STAGE_DIR)
    ctx8 = face_morphology.build_context(base8, landmarks_v1,
                                         face_doc8, sym8)
    for family, target in face_presets.APPROVED_MACROS.items():
        body, _ = face_morphology.morph(
            base8, landmarks_v1, face_doc8, sym8,
            face_presets.resolve_macro(family), ctx=ctx8)
        assert (base_data.canonical_mesh_hash(body)
                == APPROVED_ANCHOR_HASHES[target]), family


def test_nine_candidates_three_families():
    fams = {}
    for name, cand in face_presets.ANCHOR_CANDIDATES.items():
        fams.setdefault(cand["family"], []).append(name)
    assert sorted(fams) == ["androgynous", "feminine", "masculine"]
    assert all(len(v) == 3 for v in fams.values())
    assert len(face_presets.ANCHOR_CANDIDATES) == 9


def test_design_rule_battery():
    checks = face_presets.validate_candidate_vectors()
    assert [c["name"] for c in checks if not c["ok"]] == []


def test_presets_are_pure_vectors():
    """No geometry in the preset layer: every candidate is exactly
    {intent, family, params}; params values are plain numbers on
    known engine fields; resolution goes through the ENGINE's
    validator and returns a plain dict."""
    for name, cand in face_presets.ANCHOR_CANDIDATES.items():
        assert sorted(cand) == ["family", "intent", "params"], name
        for field, value in cand["params"].items():
            assert field in face_morphology.PARAM_SPECS, (name, field)
            assert isinstance(value, (int, float)), (name, field)
        resolved = face_presets.resolve(name)
        assert sorted(resolved) == sorted(face_morphology.PARAM_ORDER)


def test_resolve_unknown_candidate_is_an_error():
    with pytest.raises(face_presets.PresetError):
        face_presets.resolve("lord_beeruz")


def test_provisional_macros_retained_as_history():
    # the pre-gate provisional map stays (the reviewed pack was
    # generated with it) but is superseded by APPROVED_MACROS
    assert set(face_presets.PROVISIONAL_MACROS) == set(
        face_presets.FAMILIES)
    for family, target in face_presets.PROVISIONAL_MACROS.items():
        assert (face_presets.ANCHOR_CANDIDATES[target]["family"]
                == family)


# ---------------------------------------------------------------------------
# Safety: every candidate through the complete battery
# ---------------------------------------------------------------------------


def test_every_candidate_passes_the_full_battery(evaluation):
    failing = {name: e["failed"]
               for name, e in evaluation["results"].items()
               if not e["ok"]}
    assert failing == {}


def test_candidates_move_real_geometry(evaluation):
    for name in face_presets.ANCHOR_CANDIDATES:
        r = evaluation["results"][name]["report"]
        assert r["moved_verts"] > 3000, name
        assert r["max_displacement_m"] > 0.002, name


def test_neutral_reference_is_byte_identical(evaluation):
    assert evaluation["results"]["neutral"][
        "byte_identical_to_canonical"] is True


def test_candidate_determinism(base, landmarks_v1, face_doc, sym, ctx):
    """Same canonical + same engine version + same preset vector =
    same generated bytes (fresh context on the second run)."""
    params = face_presets.resolve("masc_b")
    body1, _ = face_morphology.morph(base, landmarks_v1, face_doc,
                                     sym, params, ctx=ctx)
    body2, _ = face_morphology.morph(base, landmarks_v1, face_doc,
                                     sym, face_presets.resolve("masc_b"))
    assert (base_data.canonical_json_bytes(body1)
            == base_data.canonical_json_bytes(body2))


def test_canonical_untouched(base):
    prov = base_data.load_provenance()
    assert (base_data.canonical_mesh_hash(base)
            == prov["canonical"]["canonical_mesh_hash"])
    assert base_data.uv_hash(base) == prov["canonical"]["uv_hash"]


# ---------------------------------------------------------------------------
# Descriptor / separation evidence
# ---------------------------------------------------------------------------


def test_descriptor_matrix_covers_all_pairs(evaluation):
    ev = evaluation["evaluation"]
    assert len(ev["matrix"]) == 45  # C(10,2): canonical + 9
    assert ev["floors"]["status"].startswith("PROPOSED")
    assert ev["floors"]["max_floor"] == 0.05
    assert ev["floors"]["key_floor"] == 0.02
    assert ev["floors"]["key_count"] == 5


def test_no_candidate_is_obviously_collapsed(evaluation):
    """The machine eliminator (obvious collapse only) keeps all nine
    — the frozen state of the S3-C evidence. The PROPOSED floors are
    reported per pair for the gate, not used to kill candidates."""
    verdicts = evaluation["evaluation"]["verdicts"]
    assert len(verdicts) == 9
    eliminated = {n: v["reasons"] for n, v in verdicts.items()
                  if v["eliminated"]}
    assert eliminated == {}


def test_eliminator_detects_actual_collapse(evaluation):
    """The obvious-collapse logic itself works: a candidate whose
    descriptors equal canonical's is eliminated."""
    descs = dict(evaluation["descriptors"])
    descs["fake_clone"] = descs["canonical"]
    face_presets.ANCHOR_CANDIDATES["fake_clone"] = {
        "family": "feminine", "intent": "clone", "params": {}}
    try:
        ev = face_presets.evaluate_candidates(descs)
        assert ev["verdicts"]["fake_clone"]["eliminated"] is True
        assert ("obviously collapsed toward canonical"
                in ev["verdicts"]["fake_clone"]["reasons"])
    finally:
        del face_presets.ANCHOR_CANDIDATES["fake_clone"]


def test_floors_evidence_recorded_not_ratified(evaluation):
    """The frozen S3-C evidence state: the feminine family and
    andro_a meet the PROPOSED floors vs canonical; the masculine
    family and andro_b/c do not (coordinated safe-envelope
    morphology cancels in the ratio keys) — recorded for the gate,
    with no threshold changed."""
    v = evaluation["evaluation"]["verdicts"]
    for name in ("fem_a", "fem_b", "fem_c", "andro_a"):
        assert v[name]["meets_proposed_floors_vs_canonical"], name
    for name in ("masc_a", "masc_b", "masc_c", "andro_b", "andro_c"):
        assert not v[name]["meets_proposed_floors_vs_canonical"], name
    # cross-family: every feminine|masculine pair meets the floors
    m = evaluation["evaluation"]["matrix"]
    for f in ("fem_a", "fem_b", "fem_c"):
        for g in ("masc_a", "masc_b", "masc_c"):
            key = f"{f}|{g}" if f"{f}|{g}" in m else f"{g}|{f}"
            assert m[key]["meets_proposed_floors"], key


# ---------------------------------------------------------------------------
# Supplementary profile measures (review evidence, non-canonical)
# ---------------------------------------------------------------------------


def test_profile_measures_present_and_deterministic(evaluation, base,
                                                    face_doc, ctx):
    profs = evaluation["profiles"]
    assert set(profs) == {"canonical"} | set(
        face_presets.ANCHOR_CANDIDATES)
    for p in profs.values():
        assert "NOT canonical" in p["note"]
        for key in ("chin_forward_m", "nose_tip_forward_m",
                    "brow_forward_m", "lip_forward_m",
                    "forehead_forward_m", "head_depth_m",
                    "cranium_depth_m"):
            assert isinstance(p[key], float)
    again = face_presets.profile_measures(base, face_doc, ctx)
    assert again == profs["canonical"]


def test_profile_measures_move_where_expected(evaluation):
    """Profile identity the frontal descriptors cannot see: the
    heavy-brow masculine candidates protrude the brow; the feminine
    candidates retract it."""
    canon = evaluation["profiles"]["canonical"]["brow_forward_m"]
    assert evaluation["profiles"]["masc_b"]["brow_forward_m"] > canon
    assert evaluation["profiles"]["fem_a"]["brow_forward_m"] < canon
    canon_chin = evaluation["profiles"]["canonical"]["chin_forward_m"]
    assert (evaluation["profiles"]["masc_b"]["chin_forward_m"]
            > canon_chin)
