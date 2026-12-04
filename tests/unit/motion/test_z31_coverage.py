"""A collision subject that shrank must be REFUSED, not scored.

THESE TESTS CALL THE PRODUCTION PATH. The Lead's three
`shrunken_scored_subject` fixtures in
`tests/unit/supervisor/test_record_is_not_live_state.py` model the rule
in a local helper (`_label_region`), so they would pass unchanged if the
real probe or the real acceptance reader got worse tomorrow. Gary's
assessment -- "the new tests illustrate the failure but do not exercise
the production probe or acceptance reader" -- is the reason this file
exists.

So every test here does one of exactly three things:

  * calls `factory.motion.pinchfeasibility.from_probe_documents` and
    `evaluate_side`, the real acceptance reader, on real probe-shaped
    documents;
  * calls `tools/af/z31_coverage.py`, the real safeguard;
  * reads the real `blender_scripts/qa/posed_hand_probe.py` SOURCE
    through the AST, which is how this repo already pins that module
    (`tests/unit/motion/test_posed_hand_probe.py`) because it imports
    `bpy` at module scope and cannot be imported on the host.

Nothing here re-implements the labelling rule, the 0.5 floor, the 0.35
cut or the collision rules, and nothing here adjusts a subject to make
itself pass.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.motion import pinchfeasibility as pinch    # noqa: E402
from tools.af import z31_coverage as cov                # noqa: E402

POSED_PROBE = REPO / "blender_scripts" / "qa" / "posed_hand_probe.py"

#: z29's real numbers. The declared thumb-shaft domain was 30 vertices
#: per side; the two rings that the even ramp left at 0.4655 and 0.4999
#: are 20 of them, and those 20 are what vanished from the re-probe.
Z29_LEFT_DOMAIN = list(range(28736, 28766))
Z29_LEFT_DROPPED = list(range(28746, 28766))


# ---------------------------------------------------------------------
# probe-shaped documents the REAL reader accepts
# ---------------------------------------------------------------------

def _probe_documents(vertex_ids, faces, *, regions=None):
    """A minimal af-posed-hand/1 pair the real reader will normalize.

    `faces` are indices into `vertex_ids`, exactly as the real probe
    emits them -- which is the whole reason a shrunken subject cannot be
    compared face-wise without going through the reader first.
    """
    regions = regions or {}
    coords = [{"F": float(v % 7), "S": float(v % 5), "N": float(v % 3)}
              for v in vertex_ids]
    probe = {
        "schema": "af-posed-hand/1",
        "read_only": True,
        "producer": "blender_scripts/qa/posed_hand_probe.py",
        "subject": {"candidate": "candidate.blend",
                    "candidate_sha256": "a" * 64},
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
                    "candidate_sha256": "a" * 64},
        "sides": {"Left": {"digits": {
            "thumb": {"vertex_ids": [vertex_ids[0]]},
            "index": {"vertex_ids": [vertex_ids[1]]},
        }}},
    }
    return probe, pads


def _read(probe, pads, vertex_ids):
    """Drive the REAL acceptance reader."""
    control = pinch.synthetic_control("positive", "Left")
    digest = hashlib.sha256(
        f"probe:{'b' * 64}\npads:{'c' * 64}\n".encode("ascii")).hexdigest()
    facts = copy.deepcopy(control["opposition_facts"])
    facts["candidate"] = "a" * 64
    facts["evidence_digest"] = digest
    return pinch.from_probe_documents(
        probe, pads, "Left", {v: 0.8 for v in vertex_ids},
        probe_sha256="b" * 64, pads_sha256="c" * 64,
        opposition_facts=facts,
        opposition_thresholds=control["opposition_thresholds"])


def _reference_and_shrunken():
    """One mesh, probed twice; the second lost 4 vertices to the floor.

    The geometry is identical. Only the LABELLING changed, which is
    exactly z29's case reduced to something a host test can run.
    """
    full = [101, 102, 103, 104, 105, 106, 107, 108]
    faces = [[0, 1, 2], [2, 3, 4], [4, 5, 6], [5, 6, 7]]
    reference = _read(*_probe_documents(full, faces), vertex_ids=full)

    kept = [101, 102, 103, 104]
    # The probe re-indexes faces into the surviving order and silently
    # drops every face that lost a corner. This is that, by hand.
    survivors = [[0, 1, 2], [2, 3, 0]]
    candidate = _read(*_probe_documents(kept, survivors), vertex_ids=kept)
    return reference, candidate


# ---------------------------------------------------------------------
# 1. the blindness is real, in the real reader
# ---------------------------------------------------------------------

@pytest.mark.record_not_live
def test_the_real_acceptance_reader_accepts_a_shrunken_subject():
    """The defect, proven against production rather than described.

    `_validate_subject` opens with `known = set(vertex_ids)` and checks
    everything against the subject's OWN declared set, so a subject that
    lost half its vertices is perfectly self-consistent and draws not one
    complaint. If this test ever fails, the reader grew an exogenous
    reference of its own and this lane's wrapper can be retired.

    Asserted against the real validator, and separately against the real
    `evaluate_side`, whose stop reasons never mention coverage. The
    synthetic pads here do trip an unrelated `opposition_facts` check --
    that is named rather than suppressed, because a blanket "no STOP"
    assertion would have hidden it.
    """
    _, candidate = _reference_and_shrunken()

    assert pinch._validate_subject(candidate) == []
    assert len(candidate["vertex_ids"]) == 4

    reasons = pinch.evaluate_side(candidate).get("stop_reasons") or []
    assert reasons == [
        "opposition_facts.endpoint_surface_gap_mm does not match the "
        "evaluated pad vertex measurement"]


@pytest.mark.record_not_live
def test_the_real_reader_gives_the_smaller_subject_fewer_faces_to_score():
    """The count falls for a bookkeeping reason. That is not a repair."""
    reference, candidate = _reference_and_shrunken()

    assert len(reference["faces"]) == 4
    assert len(candidate["faces"]) == 2
    assert len(candidate["vertex_ids"]) < len(reference["vertex_ids"])


# ---------------------------------------------------------------------
# 2. the safeguard refuses it
# ---------------------------------------------------------------------

@pytest.mark.record_not_live
def test_the_safeguard_refuses_the_subject_the_reader_accepted():
    reference, candidate = _reference_and_shrunken()

    certificate = cov.certify(reference, candidate, side="Left")

    assert certificate["status"] == cov.REFUSED
    reasons = {row["reason"] for row in certificate["reasons"]}
    assert cov.VERTICES_LEFT in reasons
    assert cov.FACES_LEFT_BY_VERTEX in reasons


def test_require_certified_raises_so_a_caller_cannot_continue_past_it():
    """A refusal a caller may ignore is warn-and-continue by accident."""
    reference, candidate = _reference_and_shrunken()

    with pytest.raises(cov.CoverageRefused) as caught:
        cov.require_certified(reference, candidate, side="Left")

    assert caught.value.certificate["status"] == cov.REFUSED
    assert caught.value.certificate["delta"]["vertices"]["dropped"] == [
        105, 106, 107, 108]


def test_the_wrapper_calls_the_real_reader_and_then_refuses():
    """The production seam, end to end, on real documents."""
    full = [101, 102, 103, 104, 105, 106]
    reference = _read(*_probe_documents(full, [[0, 1, 2], [3, 4, 5]]),
                      vertex_ids=full)
    kept = [101, 102, 103]
    probe, pads = _probe_documents(kept, [[0, 1, 2]])

    with pytest.raises(cov.CoverageRefused):
        cov.subject_from_probe_documents(
            probe, pads, "Left", {v: 0.8 for v in kept},
            reference_subject=reference,
            probe_sha256="b" * 64, pads_sha256="c" * 64,
            opposition_facts=_facts_for(reference),
            opposition_thresholds=reference["opposition_thresholds"])


def _facts_for(subject):
    facts = copy.deepcopy(subject["opposition_facts"])
    facts["candidate"] = "a" * 64
    facts["evidence_digest"] = hashlib.sha256(
        f"probe:{'b' * 64}\npads:{'c' * 64}\n".encode("ascii")).hexdigest()
    return facts


def test_the_wrapper_passes_an_unshrunken_subject_through_the_real_reader():
    """The gate must not be a wall. An intact re-probe certifies."""
    full = [101, 102, 103, 104, 105, 106]
    faces = [[0, 1, 2], [3, 4, 5]]
    reference = _read(*_probe_documents(full, faces), vertex_ids=full)
    probe, pads = _probe_documents(full, faces)

    subject = cov.subject_from_probe_documents(
        probe, pads, "Left", {v: 0.8 for v in full},
        reference_subject=reference,
        probe_sha256="b" * 64, pads_sha256="c" * 64,
        opposition_facts=_facts_for(reference),
        opposition_thresholds=reference["opposition_thresholds"])

    assert subject["coverage_certificate"]["status"] == cov.CERTIFIED
    assert subject["vertex_ids"] == full
    # and it is still the real reader's own product
    assert subject["producer"] == (
        "factory.motion.pinchfeasibility.from_probe_documents")


def test_the_wrapper_has_no_default_reference():
    """A default reference would make the unestablished case permissive."""
    import inspect

    signature = inspect.signature(cov.subject_from_probe_documents)
    assert signature.parameters["reference_subject"].default is (
        inspect.Parameter.empty)


# ---------------------------------------------------------------------
# 3. identity, never counts
# ---------------------------------------------------------------------

@pytest.mark.record_not_live
def test_equal_counts_do_not_certify_when_one_dropped_as_another_arrived():
    """The exact case a count check cannot see."""
    full = [101, 102, 103, 104, 105, 106]
    faces = [[0, 1, 2], [3, 4, 5]]
    reference = _read(*_probe_documents(full, faces), vertex_ids=full)
    swapped = [101, 102, 103, 104, 105, 999]
    candidate = _read(*_probe_documents(swapped, faces), vertex_ids=swapped)

    certificate = cov.certify(reference, candidate, side="Left")

    assert certificate["status"] == cov.REFUSED
    delta = certificate["delta"]
    assert delta["vertices"]["counts_are_equal"] is True
    assert delta["vertices"]["identity_is_equal"] is False
    assert delta["vertices"]["dropped"] == [106]
    assert delta["vertices"]["introduced"] == [999]


@pytest.mark.record_not_live
def test_a_face_lost_while_every_corner_survives_is_still_a_loss():
    """The part a vertex-only check misses.

    Every vertex is present. One face is gone. A subject that keeps all
    its vertices and quietly stops scoring a triangle has still shrunk.
    """
    full = [101, 102, 103, 104, 105, 106]
    reference = _read(*_probe_documents(full, [[0, 1, 2], [3, 4, 5]]),
                      vertex_ids=full)
    candidate = _read(*_probe_documents(full, [[0, 1, 2]]), vertex_ids=full)

    certificate = cov.certify(reference, candidate, side="Left")

    assert certificate["status"] == cov.REFUSED
    reasons = {row["reason"] for row in certificate["reasons"]}
    assert reasons == {cov.FACES_LEFT_BY_TOPOLOGY}
    assert certificate["delta"]["vertices"]["identity_is_equal"] is True
    assert certificate["delta"]["faces"]["lost_by_topology"] == [
        (104, 105, 106)]


@pytest.mark.record_not_live
def test_faces_are_compared_by_original_id_not_by_probe_index():
    """Shrink the subject and every later face INDEX shifts.

    `[0, 1, 2]` means different vertices in the two documents. Comparing
    the raw index lists would report churn everywhere and agreement
    nowhere, which is why the gate sits after the reader's
    normalization.
    """
    full = [101, 102, 103, 104, 105, 106]
    reference = _read(*_probe_documents(full, [[0, 1, 2], [3, 4, 5]]),
                      vertex_ids=full)
    shifted = [104, 105, 106]
    candidate = _read(*_probe_documents(shifted, [[0, 1, 2]]),
                      vertex_ids=shifted)

    assert reference["faces"] == [[101, 102, 103], [104, 105, 106]]
    assert candidate["faces"] == [[104, 105, 106]]
    delta = cov.coverage_delta(reference, candidate)
    # the surviving face is RETAINED, not reported as churn
    assert delta["faces"]["retained"] == 1
    assert delta["faces"]["lost_by_vertex_absence"] == [(101, 102, 103)]


def test_a_reversed_winding_is_the_same_face():
    assert cov.face_key([3, 1, 2]) == cov.face_key([2, 3, 1])


# ---------------------------------------------------------------------
# 4. an unlabelled vertex is carried, never omitted
# ---------------------------------------------------------------------

def test_an_unlabelled_vertex_is_carried_with_an_explicit_marker():
    carried = cov.carry_unlabelled([1, 2, 3], {1: "thumb", 3: "index"})

    assert carried == {1: "thumb", 2: cov.UNLABELLED, 3: "index"}
    assert cov.unlabelled_vertices(carried) == [2]


def test_carrying_invents_no_vertex_and_overwrites_no_label():
    carried = cov.carry_unlabelled([1, 2], {1: "thumb", 2: "palm", 9: "x"})

    assert carried == {1: "thumb", 2: "palm"}
    assert cov.unlabelled_vertices(carried) == []


@pytest.mark.record_not_live
def test_a_vertex_absent_from_the_region_map_is_refused_not_ignored():
    """Absence with no error is the whole defect, so it is a reason."""
    full = [101, 102, 103, 104, 105, 106]
    faces = [[0, 1, 2], [3, 4, 5]]
    reference = _read(*_probe_documents(full, faces), vertex_ids=full)
    candidate = copy.deepcopy(reference)
    del candidate["vertex_region"][105]

    certificate = cov.certify(reference, candidate, side="Left")

    assert certificate["status"] == cov.REFUSED
    reasons = {row["reason"] for row in certificate["reasons"]}
    assert cov.UNLABELLED_BY_OMISSION in reasons


def test_the_same_vertex_carried_as_unlabelled_certifies():
    """Carried is acceptable; omitted is not. That is the whole rule."""
    full = [101, 102, 103, 104, 105, 106]
    faces = [[0, 1, 2], [3, 4, 5]]
    reference = _read(*_probe_documents(full, faces), vertex_ids=full)
    candidate = copy.deepcopy(reference)
    candidate["vertex_region"][105] = cov.UNLABELLED

    certificate = cov.certify(reference, candidate, side="Left")

    assert certificate["status"] == cov.CERTIFIED
    assert certificate["delta"]["labels"][
        "candidate_unlabelled_carried"] == [105]


# ---------------------------------------------------------------------
# 5. where coverage cannot be established, it REFUSES
# ---------------------------------------------------------------------

@pytest.mark.record_not_live
def test_no_reference_refuses_rather_than_certifying_by_default():
    _, candidate = _reference_and_shrunken()

    certificate = cov.certify(None, candidate, side="Left")

    assert certificate["status"] == cov.REFUSED
    assert certificate["reasons"][0]["reason"] == cov.NO_REFERENCE


@pytest.mark.record_not_live
def test_an_unusable_reference_refuses_rather_than_being_skipped():
    _, candidate = _reference_and_shrunken()

    certificate = cov.certify({"vertex_ids": []}, candidate, side="Left")

    assert certificate["status"] == cov.REFUSED
    assert certificate["reasons"][0]["reason"] == cov.UNUSABLE_REFERENCE


def test_there_is_no_verdict_between_certified_and_refused():
    """A WARN would be the warn-and-continue the brief forbids."""
    source = ast.parse(
        (REPO / "tools" / "af" / "z31_coverage.py").read_text("utf-8"))
    assigned = {node.targets[0].id
                for node in source.body
                if isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)}
    assert "CERTIFIED" in assigned and "REFUSED" in assigned
    assert not {name for name in assigned
                if name in {"WARN", "WARNED", "ADVISORY", "TOLERATED"}}


# ---------------------------------------------------------------------
# 6. the reference supplies COVERAGE ONLY
# ---------------------------------------------------------------------

@pytest.mark.record_not_live
def test_the_reference_never_supplies_a_label_to_the_candidate():
    """Old labels as a universal substitute is the OTHER blindness.

    The candidate's own labelling is what gets scored. The reference
    answers one question only: which vertices and faces were covered.
    """
    full = [101, 102, 103, 104, 105, 106]
    faces = [[0, 1, 2], [3, 4, 5]]
    reference = _read(*_probe_documents(
        full, faces, regions={v: "thumb" for v in full}), vertex_ids=full)
    candidate = _read(*_probe_documents(
        full, faces, regions={v: "little" for v in full}), vertex_ids=full)

    certificate = cov.certify(reference, candidate, side="Left")

    assert certificate["status"] == cov.CERTIFIED
    assert certificate["reference_supplies"].startswith("COVERAGE ONLY")
    flattened = repr(certificate)
    assert "thumb_body" not in flattened
    assert "little" not in flattened
    # the candidate's own labels are untouched by the gate
    assert candidate["vertex_region"][103] == "little"


def test_the_certificate_carries_no_region_labels_at_all():
    reference, candidate = _reference_and_shrunken()

    certificate = cov.certify(reference, candidate, side="Left")

    assert "vertex_region" not in repr(certificate)


# ---------------------------------------------------------------------
# 7. the real probe's source, which is where the loss originates
# ---------------------------------------------------------------------

def _surface_index_source():
    tree = ast.parse(POSED_PROBE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_surface_index":
            return node
    raise AssertionError("posed_hand_probe._surface_index is gone")


def test_the_probe_still_derives_keep_from_the_labelled_map_alone():
    """Pins the origin of the loss in the REAL probe.

    `keep = sorted(region_of)` means the exported subject IS the set of
    vertices that cleared the floor. When this line changes -- because
    the proposed hunk in
    `docs/r14/evidence/z31-coverage/REPORT.md` landed -- this test
    should be replaced by one asserting the census the hunk adds.
    """
    node = _surface_index_source()
    keeps = [n for n in ast.walk(node)
             if isinstance(n, ast.Assign)
             and isinstance(n.targets[0], ast.Name)
             and n.targets[0].id == "keep"]
    assert len(keeps) == 1
    assert ast.unparse(keeps[0]).replace(" ", "") == "keep=sorted(region_of)"


def test_the_probe_still_drops_faces_that_lost_a_corner():
    """The face half of the same silence, also from the real source."""
    node = _surface_index_source()
    comprehensions = [n for n in ast.walk(node)
                      if isinstance(n, ast.ListComp)]
    guarded = [c for c in comprehensions
               if any(ast.unparse(condition).startswith("all(")
                      for generator in c.generators
                      for condition in generator.ifs)]
    assert guarded, "the face filter changed shape; re-read _surface_index"


def test_the_probe_now_emits_the_census_a_document_needs():
    """INVERTED 2026-09-08 by the Lead, when B4 landed in the probe.

    NEGATIVE FIXTURE, kept. It USED TO assert the three census names
    were ABSENT from `_surface_index`, which is why `certify` demands a
    reference instead of reading the document: a probe side document
    reports only the vertices that SURVIVED labelling, so on its own it
    could not say how many were expected, and a subject that SHRANK
    looked identical to one that did not.

    The probe emits them now, ADDITIVELY. `keep` is untouched, so no
    scored subject moved and no collision count changed -- the census
    reports the difference the dominant-influence floor discarded
    rather than enlarging what is scored.

    `certify` still demands a reference. A document that can describe
    its own gap is not a document that may certify itself, and that
    separation is the point of rule 2.
    """
    node = _surface_index_source()
    source = ast.unparse(node)
    for census in ("mesh_vertex_total", "expected_vertex_ids",
                   "unlabelled_vertices"):
        assert census in source

    # `keep` is still built the same way and is still what is returned
    # as the scored subject -- the census may not rebind it.
    assert "keep = " not in source.split("census = ")[1]

    # A document carrying none of them still certifies nothing.
    audit = cov.audit_probe_side({"vertex_ids": [1, 2, 3]})
    assert audit["self_sufficient"] is False
    assert audit["census_fields_absent"] == [
        "mesh_vertex_total", "expected_vertex_ids", "unlabelled_vertices"]

    # And one carrying all three is self-sufficient, which is the whole
    # reason B4 exists: before it, no real candidate could produce one.
    complete = cov.audit_probe_side({
        "vertex_ids": [1, 2, 3], "mesh_vertex_total": 9,
        "expected_vertex_ids": [1, 2, 3, 4], "unlabelled_vertices": [4]})
    assert complete["self_sufficient"] is True
    assert complete["census_fields_absent"] == []


# ---------------------------------------------------------------------
# 8. the safeguard tunes nothing
# ---------------------------------------------------------------------

@pytest.mark.parametrize("forbidden", ["0.5", "0.35", "PAD_WEIGHT_FLOOR",
                                       "ring_k", "WEIGHT_FLOOR"])
def test_the_safeguard_names_no_threshold_it_could_move(forbidden):
    """It detects and refuses. It never adjusts the subject.

    Read from the CODE, not the docstring: a module that quoted a floor
    would be one edit away from tuning it.
    """
    tree = ast.parse(
        (REPO / "tools" / "af" / "z31_coverage.py").read_text("utf-8"))
    code = [node for node in tree.body
            if not (isinstance(node, ast.Expr)
                    and isinstance(node.value, ast.Constant))]
    body = "\n".join(ast.unparse(node) for node in code)
    stripped = ast.parse(body)
    for node in ast.walk(stripped):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            node.value.value = ""
    assert forbidden not in ast.unparse(stripped)


@pytest.mark.record_not_live
def test_z29s_measured_loss_is_exactly_what_the_gate_reports():
    """The real numbers, not a model of them.

    z29's declared thumb-shaft domain is 30 vertices on the Left; the
    two rings the ramp left at 0.4655 and 0.4999 are the 20 that
    vanished from the re-probe. Fed to the gate as coverage, that is
    what it must itemise -- by identity, and with the 10 survivors
    named as retained rather than counted.
    """
    faces = [[Z29_LEFT_DOMAIN[i], Z29_LEFT_DOMAIN[i + 1],
              Z29_LEFT_DOMAIN[i + 2]] for i in range(0, 27, 3)]
    reference = {"vertex_ids": Z29_LEFT_DOMAIN, "faces": faces,
                 "vertex_region": {v: "thumb" for v in Z29_LEFT_DOMAIN}}
    kept = [v for v in Z29_LEFT_DOMAIN if v not in set(Z29_LEFT_DROPPED)]
    candidate = {
        "vertex_ids": kept,
        "faces": [f for f in faces if set(f) <= set(kept)],
        "vertex_region": {v: "thumb" for v in kept},
    }

    certificate = cov.certify(reference, candidate, side="Left")

    assert certificate["status"] == cov.REFUSED
    delta = certificate["delta"]
    assert delta["vertices"]["dropped"] == Z29_LEFT_DROPPED
    assert delta["vertices"]["retained"] == 10
    assert delta["faces"]["lost_by_vertex_absence"]
