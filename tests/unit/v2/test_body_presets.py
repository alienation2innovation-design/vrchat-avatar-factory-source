"""LB-1D battery: the frozen body-candidate preset vectors.

Proves: the three LB-1D candidates (A Lean Deity / B Athletic Deity
/ C Willowy Cosmic) are pure, fully-explicit 26-field parameter
vectors (validated fields/ranges, LB-1D design rules respected);
every candidate passes the COMPLETE body-morphology safety battery
(weights + posed probes included); generation is byte-deterministic;
the FROZEN digests and derived mesh hashes are pinned (an edit to
any frozen literal fails here — the revision rule is enforced, not
aspirational); the provenance/freeze contract is durably recorded;
canonical stays untouched.
"""

from __future__ import annotations

import pytest

from builder.v2 import (
    base_data,
    body_landmarks,
    body_morphology,
    body_presets,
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
def body_doc():
    return body_landmarks.load_body_landmarks()


@pytest.fixture(scope="module")
def ctx(base, landmarks_v1, body_doc, sym):
    return body_morphology.build_context(base, landmarks_v1,
                                         body_doc, sym)


@pytest.fixture(scope="module")
def evaluation(base, landmarks_v1, body_doc, sym, ctx):
    return body_presets.evaluate_all(base, landmarks_v1, body_doc,
                                     sym, ctx=ctx)


# ---------------------------------------------------------------------------
# The FROZEN LB-1D input pins (authored at BASE 8ca874d on
# body-morphology-1.1.0 / lb1-r9-body). Changing any frozen literal
# changes these digests: per the revision rule that requires a NEW
# presets version and a new fan-out BASE_SHA — never an in-place
# edit — so a mismatch here is a frozen-input violation.
# ---------------------------------------------------------------------------

FROZEN_VECTOR_DIGESTS = {
    "lb1d_a_lean_deity":
        "0e5011d699127966e71b25ccd1746a86222523f2f38d9b676bff2d0c7d484796",
    "lb1d_b_athletic_deity":
        "1cdfb8376a5c6dd223dad03f309dc85c1d628f86f57a3113fd107412edf8a9c3",
    "lb1d_c_willowy_cosmic":
        "676908c5a5d00ad26d5a397f8e558e3c1249fab2a3bcfbc28ae9209388f0bd8b",
}
FROZEN_DERIVED_MESH_HASHES = {
    "lb1d_a_lean_deity":
        "05120cd79be5446a7955aa83d7cc52a2c9b1e49bd1fea53f5abf949e65d19016",
    "lb1d_b_athletic_deity":
        "2939fd6fb3e94995e8dee62d390df24bda6e10193bb93f7d57db7aa63569d1e2",
    "lb1d_c_willowy_cosmic":
        "65e14d6948d54f368aee34bf8f16364388f2c52cc94368bd76555a8640307261",
}
FROZEN_HEIGHTS_M = {
    "lb1d_a_lean_deity": 1.716685,
    "lb1d_b_athletic_deity": 1.695085,
    "lb1d_c_willowy_cosmic": 1.755885,
}


def test_version_status_and_milestone():
    assert (body_presets.BODY_PRESETS_VERSION
            == "lb1d-body-candidates-1.0.0")
    assert body_presets.MILESTONE == "LB-1D"
    assert "FROZEN" in body_presets.FREEZE_STATUS
    assert "NO candidate preselected" in body_presets.FREEZE_STATUS
    assert "visual gate" in body_presets.FREEZE_STATUS


def test_authoring_provenance_record():
    prov = body_presets.AUTHORING_PROVENANCE
    assert prov["engine"] == "body-morphology-1.1.0"
    assert prov["engine"] == body_morphology.BODY_MORPHOLOGY_VERSION
    assert prov["canonical_revision"] == base_data.CANONICAL_REVISION
    assert (prov["authored_at_base_sha"]
            == "8ca874d73783086fdbabc663ca4f7212dcefa8c5")
    assert prov["brief"] == "briefs/lord-beeruz.md"
    assert "verbatim" in prov["consumption_contract"]
    assert "never a worker-side patch" in prov["consumption_contract"]
    assert "new presets revision" in prov["revision_rule"]
    assert "new common fan-out BASE_SHA" in prov["revision_rule"]
    assert "PENDING" in prov["authorized_by"]


def test_three_candidates_abc():
    assert body_presets.CANDIDATE_ORDER == (
        "lb1d_a_lean_deity", "lb1d_b_athletic_deity",
        "lb1d_c_willowy_cosmic")
    assert set(body_presets.CANDIDATES) == set(
        body_presets.CANDIDATE_ORDER)
    assert [body_presets.CANDIDATES[c]["candidate_id"]
            for c in body_presets.CANDIDATE_ORDER] == ["A", "B", "C"]
    assert [body_presets.CANDIDATES[c]["display_name"]
            for c in body_presets.CANDIDATE_ORDER] == [
        "Lean Deity", "Athletic Deity", "Willowy Cosmic"]


def test_design_rule_battery():
    checks = body_presets.validate_candidate_vectors()
    assert [c["name"] for c in checks if not c["ok"]] == []


def test_presets_are_pure_fully_explicit_vectors():
    """No geometry in the preset layer: every candidate is exactly
    {candidate_id, display_name, intent, params}; params carries ALL
    26 engine fields as plain literal numbers (a frozen input has no
    implicit zeros); resolution goes through the ENGINE's validator."""
    for name, cand in body_presets.CANDIDATES.items():
        assert sorted(cand) == ["candidate_id", "display_name",
                                "intent", "params"], name
        assert (sorted(cand["params"])
                == sorted(body_morphology.PARAM_ORDER)), name
        for field, value in cand["params"].items():
            assert isinstance(value, (int, float)), (name, field)
        resolved = body_presets.resolve(name)
        assert sorted(resolved) == sorted(body_morphology.PARAM_ORDER)
        assert resolved == dict(cand["params"]), name


def test_resolve_unknown_candidate_is_an_error():
    with pytest.raises(body_presets.BodyPresetError):
        body_presets.resolve("lb1d_d_secret_winner")


def test_frozen_vector_digests_pinned():
    for name, digest in FROZEN_VECTOR_DIGESTS.items():
        assert body_presets.vector_digest(name) == digest, name


def test_gate_lb_body_approval_record_pins_candidate_a():
    """GATE-LB-BODY: Gary's selection is A, and the approval record's
    witnesses must equal the frozen/audited values — a drifted literal
    or a swapped selection is a test failure, never a silent change."""
    rec = body_presets.BODY_APPROVAL
    assert rec["gate"] == "GATE-LB-BODY"
    assert rec["decision"] == "APPROVED"
    assert rec["decided_by"].startswith("Gary Barrios")
    assert rec["selection"] == "lb1d_a_lean_deity"
    assert rec["candidate_id"] == "A"
    assert rec["display_name"] == "Lean Deity"
    assert body_presets.APPROVED_BODY == rec["selection"]
    assert rec["selection"] in body_presets.CANDIDATES
    assert rec["engine"] == body_morphology.BODY_MORPHOLOGY_VERSION
    assert rec["presets"] == body_presets.BODY_PRESETS_VERSION
    assert rec["canonical_revision"] == base_data.CANONICAL_REVISION
    w = rec["witnesses"]
    assert w["vector_digest"] == FROZEN_VECTOR_DIGESTS[rec["selection"]]
    assert (w["derived_mesh_hash"]
            == FROZEN_DERIVED_MESH_HASHES[rec["selection"]])
    assert w["standing_height_m"] == FROZEN_HEIGHTS_M[rec["selection"]]
    assert w["worst_pose_stretch"] <= 2.8
    # the gate promotes nothing and authorizes only LB-2
    assert "NO canonical promotion" in rec["authorizes"]
    assert "DEFERRED to LB-13" in rec["world_scale"]


def test_resolve_approved_body_is_candidate_a_verbatim():
    approved = body_presets.resolve_approved_body()
    assert approved == body_presets.resolve("lb1d_a_lean_deity")
    assert sorted(approved) == sorted(body_morphology.PARAM_ORDER)
    record = body_presets.approved_body_record()
    assert (record["computed"]["vector_digest"]
            == record["witnesses"]["vector_digest"])
    assert (record["computed"]["predicted_height_m"]
            == record["witnesses"]["standing_height_m"])
    assert record["computed"]["params"] == approved


def test_spec_document_is_the_digest_subject():
    for name in body_presets.CANDIDATE_ORDER:
        doc = body_presets.spec_document(name)
        assert doc["frozen"] is True
        assert doc["milestone"] == "LB-1D"
        assert doc["presets_version"] == "lb1d-body-candidates-1.0.0"
        assert doc["engine"] == body_morphology.BODY_MORPHOLOGY_VERSION
        assert doc["canonical_revision"] == base_data.CANONICAL_REVISION
        assert (base_data.sha256_of_canonical(doc)
                == FROZEN_VECTOR_DIGESTS[name])


# ---------------------------------------------------------------------------
# Safety: every candidate through the complete battery
# ---------------------------------------------------------------------------


def test_every_candidate_passes_the_full_battery(evaluation):
    failing = {name: e["failed"]
               for name, e in evaluation["results"].items()
               if not e["ok"]}
    assert failing == {}
    # the battery ran WITH weights + posed probes
    for name in body_presets.CANDIDATE_ORDER:
        stretch = evaluation["results"][name]["pose_stretch"]
        assert stretch is not None, name
        assert max(stretch.values()) <= 2.8, (name, stretch)


def test_candidates_regenerate_the_frozen_bytes(evaluation):
    """Same canonical + same engine + the frozen vector = the pinned
    derived mesh bytes — the determinism contract the production
    fan-out and the AF-A0C clean-room audit rely on."""
    assert evaluation["mesh_hashes"] == FROZEN_DERIVED_MESH_HASHES


def test_candidate_heights_frozen_and_ordered(evaluation):
    assert evaluation["heights_m"] == FROZEN_HEIGHTS_M
    assert (evaluation["predicted_heights_m"]
            == evaluation["heights_m"])
    # C is the tallest, then A, then B; all inside the frozen reach
    lo, hi = body_morphology.stature_reach()
    for name, h in evaluation["heights_m"].items():
        assert lo <= h <= hi, (name, h)
    assert (FROZEN_HEIGHTS_M["lb1d_c_willowy_cosmic"]
            > FROZEN_HEIGHTS_M["lb1d_a_lean_deity"]
            > FROZEN_HEIGHTS_M["lb1d_b_athletic_deity"])


def test_neutral_reference_is_byte_identical(evaluation):
    assert evaluation["results"]["neutral"][
        "byte_identical_to_canonical"] is True


def test_candidate_determinism_fresh_context(base, landmarks_v1,
                                             body_doc, sym, ctx):
    """Fresh context, same frozen vector -> same bytes."""
    params = body_presets.resolve("lb1d_b_athletic_deity")
    body1, _ = body_morphology.morph(base, landmarks_v1, body_doc,
                                     sym, params, ctx=ctx)
    body2, _ = body_morphology.morph(
        base, landmarks_v1, body_doc, sym,
        body_presets.resolve("lb1d_b_athletic_deity"))
    assert (base_data.canonical_json_bytes(body1)
            == base_data.canonical_json_bytes(body2))
    assert (base_data.canonical_mesh_hash(body1)
            == FROZEN_DERIVED_MESH_HASHES["lb1d_b_athletic_deity"])


def test_canonical_untouched(base):
    prov = base_data.load_provenance()
    assert (base_data.canonical_mesh_hash(base)
            == prov["canonical"]["canonical_mesh_hash"])
    assert base_data.uv_hash(base) == prov["canonical"]["uv_hash"]


# ---------------------------------------------------------------------------
# Differentiation / separation evidence
# ---------------------------------------------------------------------------


def test_pairwise_parameter_differentiation():
    resolved = {n: body_presets.resolve(n)
                for n in body_presets.CANDIDATE_ORDER}
    order = body_presets.CANDIDATE_ORDER
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            over = [f for f in body_morphology.PARAM_ORDER
                    if abs(resolved[a][f] - resolved[b][f])
                    >= body_presets.DIFF_FLOOR - 1e-9]
            assert len(over) >= body_presets.DIFF_COUNT_MIN, (a, b,
                                                              over)


def test_separation_evidence_reported_not_ratified(evaluation):
    sep = evaluation["separation"]
    assert "no body separation floor is ratified" in sep["note"]
    assert len(sep["matrix"]) == 6  # C(4,2): canonical + 3
    # every candidate clearly departs from canonical under the
    # frozen instrument (evidence, not a ratified floor)
    for name in body_presets.CANDIDATE_ORDER:
        pair = sep["matrix"][f"canonical|{name}"]
        assert pair["max_delta"] > 0.3, (name, pair)


def test_design_intent_stays_lean_athletic():
    """The frozen authoring rules on the literals themselves: mass
    band, cliff-side signs, chest resorb, stature direction."""
    for name in body_presets.CANDIDATE_ORDER:
        p = body_presets.CANDIDATES[name]["params"]
        for f in body_morphology.MASS_FIELDS:
            if f == "abdomen_definition":
                assert p[f] >= 0.0, (name, f)
            else:
                assert (body_presets.MASS_MIN <= p[f]
                        <= body_presets.MASS_MAX), (name, f)
        for f in body_presets.NONNEGATIVE_FIELDS:
            assert p[f] >= 0.0, (name, f)
        assert p["breast_volume"] <= body_presets.CHEST_RESORB_MAX, name
