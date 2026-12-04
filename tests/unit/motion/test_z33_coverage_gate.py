"""A coverage refusal must PREVENT PASS at the entrypoint that decides it.

WHY THIS FILE IS NOT test_z31_coverage.py AGAIN. z31 proved the defect
and built a correct safeguard. This file starts from the measurement
that z31's safeguard is NOT REACHED: `subject_from_probe_documents` has
zero call sites outside z31's own tests, and the only production caller
of the real acceptance entrypoint -- `tools/af/z25_evaluated_feasibility.py`
-- calls `pinchfeasibility.evaluate_side` directly. A safeguard nothing
calls protects nothing.

So every test here does one of exactly four things:

  * calls `factory.motion.pinchfeasibility.from_probe_documents` and
    `evaluate_side`, the REAL reader and the REAL acceptance entrypoint,
    on real probe-shaped documents;
  * calls `tools/af/z33_coverage_gate.py`, the gate, in front of them;
  * walks repository SOURCE through the AST, never a substring scan --
    `blend_writer_census` is the standing lesson that a substring scan
    counts docstrings as call sites, and this file's own docstring
    names `subject_from_probe_documents` twice;
  * reads a COMMITTED evidence document and replays a recorded loss
    against it.

Nothing here re-implements the labelling rule, the 0.5 floor, the 0.35
cut or the collision rules; nothing adjusts a subject to make itself
pass; and `test_a_certified_subject_scores_exactly_as_production_does`
exists to prove this lane did not re-baseline the campaign while adding
a safeguard.

Every test carries `record_not_live`. Each is a NEGATIVE fixture -- a
record that WOULD have been read as present-tense truth, asserted to no
longer be.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.motion import pinchfeasibility as pinch      # noqa: E402
from tools.af import z31_coverage as z31                  # noqa: E402
from tools.af import z33_coverage_gate as gate            # noqa: E402

pytestmark = pytest.mark.record_not_live

GATE_SOURCE = REPO / "tools" / "af" / "z33_coverage_gate.py"
LINEAGE_DOC = (REPO / "docs" / "r14" / "evidence" / "z33-coverage-prod" /
               "lineage-expectation.json")
Z31_COVERAGE = (REPO / "docs" / "r14" / "evidence" / "z31-coverage" /
                "coverage.json")


# ---------------------------------------------------------------------
# probe-shaped documents the REAL reader accepts
# ---------------------------------------------------------------------

def _probe_documents(vertex_ids, faces, *, regions=None, positions=None,
                     candidate="a" * 64):
    """A minimal af-posed-hand/1 pair the real reader will normalize.

    `faces` are indices into `vertex_ids`, exactly as the real probe
    emits them -- which is why a shrunken subject cannot be compared
    face-wise without going through the reader first.
    """
    regions = regions or {}
    if positions is None:
        positions = {v: (float(v % 7), float(v % 5), float(v % 3))
                     for v in vertex_ids}
    coords = [{"F": positions[v][0], "S": positions[v][1],
               "N": positions[v][2]} for v in vertex_ids]
    probe = {
        "schema": "af-posed-hand/1",
        "read_only": True,
        "producer": "blender_scripts/qa/posed_hand_probe.py",
        "subject": {"candidate": "candidate.blend",
                    "candidate_sha256": candidate},
        "sides": {"Left": {
            "vertex_ids": list(vertex_ids),
            "vertex_region": [regions.get(v, "thumb") for v in vertex_ids],
            "faces": [list(face) for face in faces],
            "faces_index_into": "the per-side vertex_ids order",
            "frames": [{"frac": frac, "co_palm_mm": copy.deepcopy(coords)}
                       for frac in (0.0, 1.0)],
        }},
    }
    pads = {
        "schema": "af-pad-coordinates/1",
        "subject": {"candidate": "candidate.blend",
                    "candidate_sha256": candidate},
        "sides": {"Left": {"digits": {
            "thumb": {"vertex_ids": [vertex_ids[0]]},
            "index": {"vertex_ids": [vertex_ids[1]]},
        }}},
    }
    return probe, pads


def _read(probe, pads, vertex_ids, *, endpoint_gap=None, candidate="a" * 64):
    """Drive the REAL acceptance reader."""
    control = pinch.synthetic_control("positive", "Left")
    digest = hashlib.sha256(
        f"probe:{'b' * 64}\npads:{'c' * 64}\n".encode("ascii")).hexdigest()
    facts = copy.deepcopy(control["opposition_facts"])
    facts["candidate"] = candidate
    facts["evidence_digest"] = digest
    if endpoint_gap is not None:
        facts["endpoint_surface_gap_mm"] = endpoint_gap
    return pinch.from_probe_documents(
        probe, pads, "Left", {v: 0.8 for v in vertex_ids},
        probe_sha256="b" * 64, pads_sha256="c" * 64,
        opposition_facts=facts,
        opposition_thresholds=control["opposition_thresholds"])


FULL = [101, 102, 103, 104, 105, 106, 107, 108]
FULL_FACES = [[0, 1, 2], [2, 3, 4], [4, 5, 6], [5, 6, 7]]


def _reference_subject():
    """The subject as the LINEAGE says it should be: nothing lost."""
    return _read(*_probe_documents(FULL, FULL_FACES), vertex_ids=FULL)


def _passing_subject():
    """A subject the REAL acceptance entrypoint returns PASS on.

    This matters more than it looks. Every other fixture in this file
    STOPs for reasons of its own -- a measurement mismatch, an introduced
    pair -- so `status != "PASS"` would hold there even if the guard did
    nothing at all. Mutation-tested on 2026-09-07: with the downgrade in
    `guard_result` deleted, this file passed 22/22 until this fixture
    existed. A test that cannot fail is not evidence.

    `synthetic_control` is the repository's own "tiny auditable control,
    never evidence about the real avatar" -- it says nothing about
    Zyvrax, and it is used here only to obtain a genuine production PASS
    for the guard to have to overturn.
    """
    return pinch.synthetic_control("positive", "Left")


def _expectation(subject, *, faces=True, vertices=True, **overrides):
    """A well-formed, hash-bound, NON-circular lineage expectation.

    `established_by` deliberately names a different candidate, a
    different producer and no evidence digest -- an expectation that
    matched any of the subject's would be refused SELF_REFERENCE, which
    is the point of fixture 1.
    """
    establishes = {"Left": {}}
    if vertices:
        establishes["Left"]["vertex_ids"] = list(subject["vertex_ids"])
    else:
        establishes["Left"]["vertices_unestablished_because"] = "test fixture"
    if faces:
        establishes["Left"]["faces"] = [list(face)
                                        for face in subject["faces"]]
    else:
        establishes["Left"]["faces_unestablished_because"] = "test fixture"

    document = {
        "schema": gate.LINEAGE_SCHEMA,
        "lane": "z33-coverage-in-production",
        "derived_from": "the base probe, before this candidate was authored",
        "established_by": {"producer": "the base probe receipt",
                           "candidate_sha256": "e" * 64},
        "lineage": [{"step": "base mesh", "path": "base.blend",
                     "sha256": "e" * 64}],
        "establishes": establishes,
    }
    document.update(overrides)
    document["expectation_sha256"] = gate.expectation_digest(document)
    return document


def _census(subject, *, expected=None, unlabelled=None, fields=3):
    """A probe side census document, complete or deliberately not."""
    kept = list(subject["vertex_ids"])
    expected = list(expected if expected is not None else kept)
    unlabelled = list(unlabelled if unlabelled is not None else [])
    document = {"vertex_ids": kept,
                "mesh_vertex_total": max(len(expected), len(kept)) + 10,
                "expected_vertex_ids": expected,
                "unlabelled_vertices": unlabelled}
    for name in gate.CENSUS_FIELDS[fields:]:
        document.pop(name, None)
    return document


def _reasons(certificate):
    return [row["reason"] for row in certificate["reasons"]]


# =====================================================================
# PART 1 -- the defects, measured against production before any change
# =====================================================================

def test_z31s_safeguard_has_no_production_caller():
    """A safeguard nothing calls protects nothing.

    Walked through the AST, not grepped: this file's own docstring names
    `subject_from_probe_documents` twice and a substring scan would
    count both. If this ever fails because a production module started
    calling it, that is the wiring landing and this test should be
    rewritten to assert the call site rather than its absence.
    """
    callers = []
    for path in REPO.rglob("*.py"):
        parts = set(path.parts)
        if parts & {"tests", "builds", "docs", ".git", ".worktrees",
                    "worktrees", "node_modules"}:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = (func.attr if isinstance(func, ast.Attribute)
                    else func.id if isinstance(func, ast.Name) else None)
            if name == "subject_from_probe_documents":
                callers.append(str(path.relative_to(REPO)))

    assert callers == [], (
        f"z31's seam gained a production caller: {callers}")


def test_the_real_entrypoint_now_names_its_unmeasured_crossings():
    """INVERTED 2026-09-08 by the Lead, when B3a landed in production.

    NEGATIVE FIXTURE, kept. Two triangles genuinely intersect; one
    carries a region name the digit map does not know, so
    `analyse_collisions` classifies the crossing
    UNMEASURED_UNKNOWN_REGION. `evaluate_side` counts it twice -- once
    in `collision.unmeasured_intersections`, once as collar UNMEASURED
    -- and STOPped on it while reporting `stop_reasons: []`, because
    that list was assembled only from `measurement_stops` and
    `classify_collision_trajectory`.

    A caller summarising by reason therefore reported a CLEANER HAND
    THAN EXISTS. An unmeasured crossing is not a crossing that did not
    happen. The repair is in production now rather than in the gate
    above it, so a caller that never reaches z33 still gets the reason.

    STATUS-PRESERVING: `status` is computed on the line above from
    `statuses` and `measurement_stops`, and B3a touches neither. It
    adds reasons only.
    """
    subject = _unmeasured_subject()
    result = pinch.evaluate_side(subject)

    assert pinch._validate_subject(subject) == []
    assert result["status"] == "STOP"
    assert result["collision"]["unmeasured_intersections"] == 2
    assert result["collision"]["allowance"]["unmeasured"] == 2

    # The old assertion here was `== []`.
    assert result["stop_reasons"] != []
    named = [row for row in result["stop_reasons"]
             if "could not be measured" in row]
    assert len(named) == 1
    assert "2 crossing(s) could not be measured" in named[0]
    assert "2 were classified UNMEASURED against the collar" in named[0]


def _unmeasured_subject():
    ids = [101, 102, 103, 104, 105, 106]
    positions = {101: (0.0, 0.0, 0.0), 102: (10.0, 0.0, 0.0),
                 103: (0.0, 10.0, 0.0), 104: (3.0, 1.0, -5.0),
                 105: (3.0, 1.0, 5.0), 106: (3.0, 5.0, 0.0)}
    regions = {101: "thumb", 102: "thumb", 103: "thumb",
               104: "wrist", 105: "wrist", 106: "wrist"}
    documents = _probe_documents(ids, [[0, 1, 2], [3, 4, 5]],
                                 regions=regions, positions=positions)
    gap = math.dist(positions[101], positions[102])
    return _read(*documents, vertex_ids=ids, endpoint_gap=gap)


def test_the_bilateral_summary_now_keeps_both_sides_reasons():
    """INVERTED 2026-09-08 by the Lead, when B3b landed in production.

    NEGATIVE FIXTURE, kept. `evaluate_bilateral` HARDCODED a top-level
    `stop_reasons: []`, so a side that STOPped contributed its STATUS
    to the bilateral verdict and NONE of its reasons -- both sides
    stopped and neither reason reached the summary a reader actually
    consumes.

    The anchor for this repair is the reason B3b had to be reanchored:
    the literal line `"stop_reasons": [],` occurs BYTE-IDENTICALLY
    twice in `pinchfeasibility.py`, and the first is
    `synthetic_control`'s fixture, which `z25._control_results` raises
    ValueError on if it is edited.
    """
    left = _unmeasured_subject()
    right = {**copy.deepcopy(left), "side": "Right"}
    result = pinch.evaluate_bilateral({"Left": left, "Right": right})

    assert result["status"] == "STOP"

    # The old assertion here was `== []`.
    assert any(row.startswith("Left: ") for row in result["stop_reasons"])
    assert any(row.startswith("Right: ") for row in result["stop_reasons"])
    # Every side reason survives, and nothing else is invented.
    assert len(result["stop_reasons"]) == sum(
        len(result["sides"][side]["stop_reasons"])
        for side in ("Left", "Right"))


def test_z31_refuses_a_reference_carrying_no_faces():
    """INVERTED 2026-09-08 by the Lead, when B1b landed in z31 itself.

    NEGATIVE FIXTURE, kept because the defect must not come back. z31
    USED TO CERTIFY here: an empty face list disables the whole face
    half of its rule 2, so `coverage_delta` compared an empty set with
    an empty set and reported `identity_is_equal: true` -- and a reader
    took that as evidence that no face was lost. z31 keys faces by
    original vertex id precisely so a shrunken subject cannot hide a
    lost face, and then said nothing was lost when there was nothing to
    compare.

    Face coverage must be ESTABLISHED. It may not be inferred from an
    absence. The refusal now lives in z31, its durable home, rather
    than in the z33 layer above it -- which is what closes the drift
    instead of doubling it.
    """
    reference = {"vertex_ids": [1, 2, 3, 4],
                 "vertex_region": {1: "t", 2: "t", 3: "t", 4: "t"},
                 "faces": []}
    candidate = copy.deepcopy(reference)
    certificate = z31.certify(reference, candidate, side="Left")

    assert certificate["status"] == z31.REFUSED
    assert z31.FACES_UNESTABLISHED in [row["reason"]
                                       for row in certificate["reasons"]]
    # The block that WOULD have been misread is overwritten, not left
    # beside the refusal.
    assert certificate["delta"]["faces"]["UNESTABLISHED"] is True
    assert "identity_is_equal" not in certificate["delta"]["faces"]


def test_one_present_census_field_is_not_self_sufficient():
    """FLIPPED 2026-09-08 by the Lead, when B2 landed in z31 itself.

    NEGATIVE FIXTURE, kept. z31 COMPUTED `self_sufficient =
    bool(present)`, so ONE present field was enough: a document
    carrying `mesh_vertex_total` alone cannot say WHICH vertices were
    expected, and it certified anyway. This fixture used to record that
    the two modules DISAGREED about it.

    They agree now. The repair went into z31, its durable home, rather
    than staying in the z33 layer above it -- which is the same move
    B1b/B1c made for face coverage, and for the same reason: two
    modules answering one question differently is drift, and the fix
    belongs where the question is asked.

    What z33 still adds is COHERENCE, not presence: `partial`, and the
    named absent fields, because "present but incomplete" and "absent"
    need different repairs and must not read the same.
    """
    one_field = {"vertex_ids": [1, 2], "mesh_vertex_total": 29218}

    # Both modules now refuse it. The old assertion here was `is True`.
    assert z31.audit_probe_side(one_field)["self_sufficient"] is False
    assert z31.audit_probe_side(one_field)["partial"] is True

    audit = gate.audit_probe_side(one_field)
    assert audit["self_sufficient"] is False
    assert audit["partial"] is True
    assert audit["census_fields_absent"] == ["expected_vertex_ids",
                                             "unlabelled_vertices"]

    # And a document carrying ALL THREE is self-sufficient in both, so
    # the flip is a real distinction and not a blanket refusal.
    complete = {"vertex_ids": [1, 2], "mesh_vertex_total": 29218,
                "expected_vertex_ids": [1, 2], "unlabelled_vertices": []}
    assert z31.audit_probe_side(complete)["self_sufficient"] is True
    assert z31.audit_probe_side(complete)["partial"] is False


# =====================================================================
# PART 2 -- the six negative fixtures, at the production entrypoint
# =====================================================================

def test_1_a_candidate_validated_against_itself_is_refused():
    """Self-reference. The subject agrees with itself perfectly.

    Three separate ways an expectation can secretly BE the candidate --
    same candidate hash, same evidence digest, same producer -- each
    caught by name, because a lineage field that merely echoes the
    subject is the circularity this lane exists to close.
    """
    subject = _reference_subject()

    for field, value in (("candidate_sha256", subject["candidate_sha256"]),
                         ("evidence_digest", subject["evidence_digest"]),
                         ("producer", subject["producer"])):
        document = _expectation(subject)
        document["established_by"] = {field: value}
        document["expectation_sha256"] = gate.expectation_digest(document)
        certificate = gate.certify_subject(subject, document)
        assert certificate["status"] == gate.REFUSED, field
        assert gate.SELF_REFERENCE in _reasons(certificate), field

    # ...and the acceptance entrypoint cannot come back PASS on it, on a
    # subject production DOES return PASS on.
    passing = _passing_subject()
    document = _expectation(passing)
    document["established_by"] = {"candidate_sha256":
                                  passing["candidate_sha256"]}
    document["expectation_sha256"] = gate.expectation_digest(document)

    assert pinch.evaluate_side(passing)["status"] == "PASS"
    guarded = gate.certified_evaluate_side(passing, document)
    assert guarded["status"] == "STOP"
    assert guarded["coverage_status"] == gate.REFUSED


def test_2_a_vertex_whose_mass_went_to_zero_is_refused():
    """z29's case: two rings fell under the 0.5 floor and vanished.

    The mesh is unchanged; only the LABELLING moved. The probe emits
    only the survivors and the acceptance reader validates the survivors
    against themselves, so nothing complains. The gate refuses, and
    names the vertices.
    """
    reference = _reference_subject()
    kept = [101, 102, 103, 104]
    survivors = [[0, 1, 2], [2, 3, 0]]
    candidate = _read(*_probe_documents(kept, survivors), vertex_ids=kept)

    assert pinch._validate_subject(candidate) == []      # still blind

    certificate = gate.certify_subject(candidate, _expectation(reference))
    assert certificate["status"] == gate.REFUSED
    assert z31.VERTICES_LEFT in _reasons(certificate)
    assert certificate["delta"]["vertices"]["dropped"] == [105, 106, 107, 108]

    guarded = gate.certified_evaluate_side(candidate, _expectation(reference))
    assert guarded["status"] != "PASS"
    assert any("VERTICES_LEFT_THE_SUBJECT" in row
               for row in guarded["stop_reasons"])


def test_3_an_equal_count_identity_swap_is_refused():
    """One vertex out, another in, count unchanged.

    A count check passes this. Identity does not, and an introduced
    vertex never offsets a dropped one.
    """
    reference = _reference_subject()
    swapped = [101, 102, 103, 104, 105, 106, 107, 199]
    candidate = _read(*_probe_documents(swapped, FULL_FACES),
                      vertex_ids=swapped)

    certificate = gate.certify_subject(candidate, _expectation(reference))
    delta = certificate["delta"]["vertices"]

    assert delta["counts_are_equal"] is True
    assert delta["identity_is_equal"] is False
    assert delta["dropped"] == [108]
    assert delta["introduced"] == [199]
    assert certificate["status"] == gate.REFUSED
    assert z31.VERTICES_LEFT in _reasons(certificate)


def test_4_a_face_that_lost_a_corner_is_refused():
    """Face coverage, both ways it can be lost.

    A face whose vertices are no longer all present leaves the subject
    with them; a face that is gone while every corner survives is
    invisible to a vertex-only check. They are named separately because
    they need different repairs.
    """
    reference = _reference_subject()

    kept = [101, 102, 103, 104]
    by_vertex = _read(*_probe_documents(kept, [[0, 1, 2], [2, 3, 0]]),
                      vertex_ids=kept)
    certificate = gate.certify_subject(by_vertex, _expectation(reference))
    assert z31.FACES_LEFT_BY_VERTEX in _reasons(certificate)

    # Every corner still present, one face simply gone.
    fewer_faces = _read(*_probe_documents(FULL, FULL_FACES[:-1]),
                        vertex_ids=FULL)
    certificate = gate.certify_subject(fewer_faces, _expectation(reference))
    assert certificate["status"] == gate.REFUSED
    assert z31.FACES_LEFT_BY_TOPOLOGY in _reasons(certificate)
    assert certificate["delta"]["vertices"]["identity_is_equal"] is True

    guarded = gate.certified_evaluate_side(fewer_faces,
                                           _expectation(reference))
    assert guarded["status"] != "PASS"


def test_5_evidence_that_exists_but_does_not_cover_is_refused():
    """Absent, incomplete and incoherent census evidence each refuse.

    Absence is a refusal, never a pass -- and "present but does not say
    enough" is a distinct verdict from "not there", because a reader
    that conflates them repairs the wrong thing.
    """
    subject = _reference_subject()
    expectation = _expectation(subject)

    absent = gate.certify_subject(subject, expectation, require_census=True)
    assert gate.ABSENT_CENSUS in _reasons(absent)

    no_fields = gate.certify_subject(
        subject, expectation, probe_side_doc={"vertex_ids": FULL})
    assert gate.ABSENT_CENSUS in _reasons(no_fields)

    incomplete = gate.certify_subject(
        subject, expectation, probe_side_doc=_census(subject, fields=2))
    assert gate.INCOMPLETE_CENSUS in _reasons(incomplete)

    # Present, complete -- and it does not cover: 4 expected vertices are
    # neither kept nor carried as unlabelled, so they are absent by
    # omission and the census reports a hand it never counted.
    incoherent = gate.certify_subject(
        subject, expectation,
        probe_side_doc=_census(subject, expected=FULL + [201, 202, 203, 204]))
    assert gate.INCOHERENT_CENSUS in _reasons(incoherent)
    assert "absent by omission" in json.dumps(incoherent["reasons"])

    complete = gate.certify_subject(subject, expectation,
                                    probe_side_doc=_census(subject))
    assert complete["status"] == gate.CERTIFIED


def test_6_a_caller_that_swallows_the_refusal_still_cannot_report_pass():
    """Raising is necessary and NOT sufficient -- an `except` eats it.

    This is the mechanism that turns a correct safeguard into a
    decorative one, so the guarded result carries the downgrade in
    `status` itself. A caller that reads only `status` -- every caller
    in this repo -- cannot get PASS out of a refusal it ignored.
    """
    subject = _passing_subject()

    swallowed = False
    try:
        gate.require_certified_subject(subject, None)   # no lineage at all
    except gate.CoverageRefused:
        swallowed = True                                # the caller ignores it
    assert swallowed

    certificate = gate.certify_subject(subject, None)
    raw = pinch.evaluate_side(subject)
    guarded = gate.guard_result(raw, certificate)

    assert raw["status"] == "PASS"                      # production said PASS
    assert guarded["status"] == "STOP"                  # the guard, alone
    assert guarded["coverage_status"] == gate.REFUSED
    assert any(row.startswith("COVERAGE NO_LINEAGE_EXPECTATION")
               for row in guarded["stop_reasons"])

    verdict = gate.reported_status_is_honest(guarded, "PASS")
    assert verdict["honest"] is False
    assert verdict["reason"] == gate.SWALLOWED

    # A missing certificate is refused too. There is no permissive
    # default anywhere on this path.
    assert gate.guard_result(raw, None)["status"] == "STOP"


# =====================================================================
# PART 3 -- the repairs, and what they must NOT move
# =====================================================================

def test_the_guard_propagates_unmeasured_crossings_into_the_summary():
    """The repair for the first test in this file.

    The status was already STOP; what was missing was any reason a
    summariser could read. The guard adds one naming both counts, and it
    only ever ADDS -- the production reasons it received are still
    there, in order.
    """
    subject = _unmeasured_subject()
    raw = pinch.evaluate_side(subject)
    guarded = gate.guard_result(raw, gate.certify_subject(
        subject, _expectation(subject)))

    # Production names it now (B3a), so this is no longer empty -- the
    # guard is a SECOND layer over a base that reports, not the only
    # layer over a base that stays silent.
    assert raw["stop_reasons"] != []
    assert guarded["status"] == "STOP"
    named = [row for row in guarded["stop_reasons"]
             if gate.UNMEASURED_CROSSINGS in row]
    assert len(named) == 1
    assert "2 crossing(s) could not be measured" in named[0]
    # ONLY EVER ADDS: every production reason is still there, in order.
    assert guarded["stop_reasons"][:len(raw["stop_reasons"])] ==         raw["stop_reasons"]

    rows = gate.unmeasured_reasons(raw)
    assert rows[0]["unmeasured_intersections"] == 2
    assert rows[0]["collar_unmeasured"] == 2


def test_the_guarded_bilateral_summary_keeps_every_side_reason():
    """The repair for the discarded bilateral summary."""
    left = _unmeasured_subject()
    right = {**copy.deepcopy(left), "side": "Right"}
    subjects = {"Left": left, "Right": right}
    expectations = {"Left": _expectation(left),
                    "Right": _expectation({**right,
                                           "vertex_ids": right["vertex_ids"],
                                           "faces": right["faces"]})}

    raw = pinch.evaluate_bilateral(subjects)
    guarded = gate.certified_evaluate_bilateral(subjects, expectations)

    # B3b made production keep them, so the raw summary is no longer
    # empty. The guard's job here is now additive, not remedial.
    assert raw["stop_reasons"] != []
    assert guarded["status"] == "STOP"
    assert any(row.startswith("Left: ") for row in guarded["stop_reasons"])
    assert any(row.startswith("Right: ") for row in guarded["stop_reasons"])
    # Every raw row survives the guard.
    for row in raw["stop_reasons"]:
        assert row in guarded["stop_reasons"]
    # And every row is attributable: a side prefix, the guard's own
    # named reason, or a coverage refusal. Nothing anonymous.
    assert all(row.startswith("Left: ") or row.startswith("Right: ")
               or gate.UNMEASURED_CROSSINGS in row or "COVERAGE" in row
               for row in guarded["stop_reasons"])


def test_a_certified_subject_scores_exactly_as_production_does():
    """ADDITIVE CENSUS FIRST -- this lane did not re-baseline the campaign.

    Gary's integration order: enlarging the scored subject would move
    every collision count this campaign has recorded, and that is a
    separate decision. So on a CERTIFIED subject the gate must be
    transparent -- same status, same collision counts, same pad gap,
    same reasons -- and it adds keys rather than changing values.
    """
    subject = _reference_subject()
    expectation = _expectation(subject)
    certificate = gate.certify_subject(subject, expectation)
    assert certificate["status"] == gate.CERTIFIED

    raw = pinch.evaluate_side(subject)
    guarded = gate.certified_evaluate_side(subject, expectation)

    assert guarded["status"] == raw["status"]
    assert guarded["stop_reasons"] == raw["stop_reasons"]
    assert guarded["min_pad_vertex_gap_mm"] == raw["min_pad_vertex_gap_mm"]
    for field in ("forbidden_intersections", "unmeasured_intersections",
                  "introduced_pair_count", "rest_whitelist_pair_count"):
        assert guarded["collision"][field] == raw["collision"][field], field
    assert (guarded["collision"]["allowance"]["document_sha256"]
            == raw["collision"]["allowance"]["document_sha256"])

    added = set(guarded) - set(raw)
    assert added == {"coverage_certificate", "coverage_status",
                     "coverage_guarded_by"}

    # And the guard must not break a legitimate PASS: certified coverage
    # over a production PASS stays PASS, with no reason invented.
    passing = _passing_subject()
    certified = gate.certified_evaluate_side(passing, _expectation(passing))
    assert pinch.evaluate_side(passing)["status"] == "PASS"
    assert certified["coverage_status"] == gate.CERTIFIED
    assert certified["status"] == "PASS"
    assert certified["stop_reasons"] == []


def test_the_gate_never_enlarges_the_scored_subject():
    """It does not silently widen `keep`, and it supplies no label.

    The reference answers exactly one question -- which vertices and
    faces were covered. Making old labels a substitute for candidate
    verification would replace one blindness with another.
    """
    subject = _reference_subject()
    before = copy.deepcopy(subject)
    guarded = gate.certified_evaluate_side(subject, _expectation(subject))

    assert subject == before                      # the subject is untouched
    certificate = guarded["coverage_certificate"]
    assert "vertex_region" not in json.dumps(certificate["expectation"])
    for label in ("thumb_body", "index_pad", "thumb_pad", "unlabelled"):
        assert label not in json.dumps(certificate["expectation"])


def test_the_gate_changes_no_threshold():
    """The 0.5 floor, the 0.35 cut, ring_k, 5 mm and O4 are untouched.

    Asserted from the module's AST, not from its docstring -- a module
    that merely QUOTED a floor would fail this, which is the point.
    """
    tree = ast.parse(GATE_SOURCE.read_text(encoding="utf-8"))
    floats = [node.value for node in ast.walk(tree)
              if isinstance(node, ast.Constant)
              and isinstance(node.value, float)]
    assert floats == []

    assigned = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned.add(target.id)
    forbidden = {"WEIGHT_FLOOR", "COLLAR_RING_K", "PINCH_CEILING_MM",
                 "DISTAL_FRACTION", "INTERSECTION_EPS_MM"}
    assert assigned & forbidden == set()


# =====================================================================
# PART 4 -- the lineage binding
# =====================================================================

def test_an_expectation_derived_from_the_candidates_own_weights_is_refused():
    """Weights that fell under the floor generate a matching expectation.

    An expectation derived from the candidate's current weights agrees
    with the loss exactly, so it certifies the shrunken subject. Naming
    the circular source is refused rather than trusted.
    """
    subject = _reference_subject()
    for source in ("candidate_weights", "candidate_region_labels",
                   "self", "candidate_probe"):
        document = _expectation(subject, derived_from=source)
        certificate = gate.certify_subject(subject, document)
        assert certificate["status"] == gate.REFUSED, source
        assert gate.CIRCULAR_DERIVATION in _reasons(certificate), source

    missing = _expectation(subject)
    missing.pop("derived_from")
    missing["expectation_sha256"] = gate.expectation_digest(missing)
    assert gate.UNUSABLE_LINEAGE in _reasons(
        gate.certify_subject(subject, missing))


def test_an_edited_expectation_breaks_its_hash_binding():
    """Widening the expectation to match a shrunken candidate is caught.

    This is the attack the binding exists for: a candidate lost four
    vertices, so someone removes them from `establishes` and the gate
    goes quiet. The digest no longer matches its content and the gate
    refuses instead.
    """
    subject = _reference_subject()
    document = _expectation(subject)
    assert gate.certify_subject(subject, document)["status"] == gate.CERTIFIED

    document["establishes"]["Left"]["vertex_ids"] = FULL[:4]
    certificate = gate.certify_subject(subject, document)

    assert certificate["status"] == gate.REFUSED
    assert gate.NOT_HASH_BOUND in _reasons(certificate)

    no_lineage = _expectation(subject, lineage=[])
    assert gate.UNUSABLE_LINEAGE in _reasons(
        gate.certify_subject(subject, no_lineage))

    short_hash = _expectation(subject, lineage=[{"path": "b", "sha256": "ab"}])
    assert gate.UNUSABLE_LINEAGE in _reasons(
        gate.certify_subject(subject, short_hash))


def test_a_half_established_expectation_refuses_the_half_it_can_see():
    """Rule 6. Vertices AND faces, or nothing.

    An expectation that establishes vertices and is silent about faces
    does not certify the vertex half -- but it still MEASURES it, because
    a refusal that will not say which vertices left is a claim rather
    than evidence.
    """
    reference = _reference_subject()
    kept = [101, 102, 103, 104]
    candidate = _read(*_probe_documents(kept, [[0, 1, 2], [2, 3, 0]]),
                      vertex_ids=kept)

    faceless = gate.certify_subject(candidate,
                                    _expectation(reference, faces=False))
    assert faceless["status"] == gate.REFUSED
    assert gate.UNESTABLISHED_FACES in _reasons(faceless)
    assert z31.VERTICES_LEFT in _reasons(faceless)
    assert faceless["delta"]["vertices"]["dropped"] == [105, 106, 107, 108]
    # THE WORDING IS Z31'S NOW, not z33's. B1c removed z33's rewrite of
    # this block; z31 writes it itself at the point it refuses. Two
    # layers naming one fact was layering, but two layers WORDING it
    # differently was the drift.
    assert faceless["delta"]["faces"] == {
        "UNESTABLISHED": True,
        "why": ("the reference declares no faces, so face coverage was "
                "not measured and may not be reported as clean")}

    vertexless = gate.certify_subject(candidate,
                                      _expectation(reference, vertices=False))
    assert gate.UNESTABLISHED_VERTICES in _reasons(vertexless)

    silent = gate.certify_subject(candidate, {"schema": gate.LINEAGE_SCHEMA})
    assert gate.UNUSABLE_LINEAGE in _reasons(silent)


def test_the_committed_lineage_expectation_refuses_the_delivered_candidate():
    """The real document, the real recorded loss, replayed.

    `docs/r14/evidence/z33-coverage-prod/lineage-expectation.json` binds
    z29's declared thumb-shaft domain -- 30 vertices per side, re-derived
    from the MESH ALONE by the writer before the re-probe, so not from
    the labels the candidate carries now -- to the base by z28's
    independent census. z31 measured that only 10 survive per side.

    This is a REPLAY of committed evidence, not a live probe: no Blender
    ran in this lane. It asserts that the shipped expectation, applied to
    the loss the campaign already recorded, refuses.
    """
    document = json.loads(LINEAGE_DOC.read_text(encoding="utf-8"))
    recorded = json.loads(Z31_COVERAGE.read_text(encoding="utf-8"))

    assert document["schema"] == gate.LINEAGE_SCHEMA
    assert (gate.expectation_digest(document)
            == document["expectation_sha256"])

    for side in ("Left", "Right"):
        expected = document["establishes"][side]["vertex_ids"]
        vanished = recorded["the_loss_z29_measured"][side][
            "vertices_that_vanished_from_the_reprobe"]
        survivors = sorted(set(expected) - set(vanished))
        subject = {
            "side": side,
            "candidate_sha256": document["subject_under_test"][
                "candidate_sha256"],
            "evidence_digest": "d" * 64,
            "producer": "factory.motion.pinchfeasibility.from_probe_documents",
            "vertex_ids": survivors,
            "faces": [],
            "vertex_region": {v: "thumb_body" for v in survivors},
        }
        certificate = gate.certify_subject(subject, document)

        assert len(expected) == 30
        assert certificate["status"] == gate.REFUSED
        assert z31.VERTICES_LEFT in _reasons(certificate)
        assert gate.UNESTABLISHED_FACES in _reasons(certificate)
        assert len(certificate["delta"]["vertices"]["dropped"]) == 20
        assert (certificate["delta"]["vertices"]["retained"]
                == recorded["the_gate_run_on_those_ids"][side][
                    "vertices_retained"])

    # The expectation is bound to the BASE, never to the subject it
    # judges -- otherwise it would refuse itself as self-referential.
    assert (document["established_by"]["candidate_sha256"]
            != document["subject_under_test"]["candidate_sha256"])


# =====================================================================
# PART 5 -- the production bind
# =====================================================================

def test_enforce_binds_the_refusal_into_the_live_acceptance_module():
    """The refusal reaches callers that were never changed.

    `evaluate_bilateral` looks `evaluate_side` up as a module global, so
    one bind gates both entrypoints -- including
    `tools/af/z25_evaluated_feasibility.py`, the only production caller,
    which this lane may not edit.
    """
    subject = _passing_subject()
    assert gate.is_enforced() is False
    assert pinch.evaluate_side(subject)["status"] == "PASS"

    try:
        gate.enforce(lambda _subject: None)          # nothing established
        assert gate.is_enforced() is True

        guarded = pinch.evaluate_side(subject)
        assert guarded["coverage_status"] == gate.REFUSED
        assert guarded["status"] == "STOP"

        right = pinch.synthetic_control("positive", "Right")
        bilateral = pinch.evaluate_bilateral({"Left": subject,
                                              "Right": right})
        assert bilateral["status"] == "STOP"
        for side in ("Left", "Right"):
            assert (bilateral["sides"][side]["coverage_status"]
                    == gate.REFUSED)
    finally:
        gate.release()

    assert gate.is_enforced() is False
    assert pinch.evaluate_side(subject)["status"] == "PASS"
    assert "coverage_status" not in pinch.evaluate_side(subject)


def test_a_blanket_bind_would_break_z25s_own_control_assertions():
    """A wiring hazard, measured rather than assumed.

    `z25_evaluated_feasibility._control_results` raises ValueError when a
    control does not return its expected status, and a blanket `enforce`
    turns the positive control from PASS to STOP. So the Lead's wiring
    has to decide about the controls explicitly.

    The gate exempts NOTHING -- a synthetic control with no lineage is
    refused exactly like anything else. `is_synthetic_control` is only a
    discriminator, so a caller's resolver can declare the exemption in
    one visible place instead of the gate growing an invisible hole.
    """
    control = _passing_subject()
    assert gate.is_synthetic_control(control) is True
    assert gate.is_synthetic_control(_reference_subject()) is False

    # The gate refuses it anyway. No exemption lives in this module.
    refused = gate.certify_subject(control, None)
    assert refused["status"] == gate.REFUSED

    try:
        gate.enforce(lambda _subject: None)
        assert pinch.evaluate_side(control)["status"] == "STOP"
    finally:
        gate.release()
    assert pinch.evaluate_side(control)["status"] == "PASS"


def test_enforce_refuses_a_null_expectation_rather_than_permitting_it():
    """No default reference. A default is how a safeguard goes decorative.

    `subject_from_probe_documents` gave `reference_subject` no default
    for the same reason; `enforce` will not even accept a non-callable
    resolver.
    """
    with pytest.raises(TypeError):
        gate.enforce(None)
    assert gate.is_enforced() is False

    subject = _reference_subject()
    try:
        gate.enforce(lambda _subject: None)
        with pytest.raises(RuntimeError):
            gate.enforce(lambda _subject: None)      # never doubly bound
        assert pinch.evaluate_side(subject)["status"] != "PASS"
    finally:
        gate.release()
        gate.release()                                # idempotent
