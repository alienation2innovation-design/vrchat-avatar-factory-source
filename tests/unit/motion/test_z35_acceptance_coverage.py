"""A coverage refusal must move the VERDICT, not just a field nobody reads.

WHY THIS FILE IS NOT test_z33_coverage_gate.py AGAIN. z33 built a gate in
front of `factory.motion.pinchfeasibility.evaluate_side` and said, in its
own summary, that nothing called it. So the obvious next step is to land
z33's hunk 4 and be done. This file starts by MEASURING that step, and it
does not work:

    tools/af/z25_evaluated_feasibility.py::make_evidence -- the only
    production caller, and the place a human reads a verdict -- never
    reads `evaluate_side`'s `status`. It recomputes the side verdict from
    components and builds `side_records` by explicit field copy.

Driven against the committed z25 manifest, the ungated run and the run
with z33's guard installed produce the SAME verdict, the SAME side
statuses, and ZERO surviving coverage keys. `test_z33s_own_wiring_does_
not_move_the_production_verdict` is that measurement, and it is the
reason the rest of this file exists.

Every test here does one of exactly four things:

  * drives the REAL production entrypoint -- `make_evidence_from_manifest`
    or the `evidence` CLI -- and observes what it does. Calling the
    wrapper directly proves nothing; that is the defect being closed;
  * verifies an artifact THROUGH its committed hash before reading a
    byte of it, and refuses when the hash does not match;
  * replays a COMMITTED record against a corrected expectation;
  * walks repository SOURCE through the AST, never a substring scan.

Nothing here re-implements the labelling rule, the 0.5 floor, the 0.35
cut, `ring_k`, the 5 mm requirement or O4; nothing adjusts a subject to
make itself pass; and `test_this_lane_changed_no_threshold` asserts that
from the module's own AST.

Every test carries `record_not_live`. Each is a NEGATIVE fixture -- a
record that WOULD have been read as present-tense truth, asserted to no
longer be. The largest one here is "z33 is DELIVERED", read as "the
acceptance path is gated".

THE LIVE-ARTIFACT TESTS SKIP WHEN THE ARTIFACT IS ABSENT, AND THAT IS
NOT A PASS. The z25 manifest names absolute paths under gitignored
`builds/`. Where those are absent the production drive cannot run, so
the measurement it would make is carried instead by this lane's
COMMITTED evidence, and `test_the_committed_evidence_records_the_
measurement` asserts against that. A skip is a missing measurement, and
the committed record says what was measured, when, and against which
digests.
"""
from __future__ import annotations

import ast
import copy
import json
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.motion import pinchfeasibility as pinch          # noqa: E402
from tools.af import z25_evaluated_feasibility as z25         # noqa: E402
from tools.af import z31_coverage as z31                      # noqa: E402
from tools.af import z33_coverage_gate as gate                # noqa: E402
from tools.af import z35_acceptance_coverage as z35           # noqa: E402

pytestmark = pytest.mark.record_not_live

MODULE_SOURCE = REPO / "tools" / "af" / "z35_acceptance_coverage.py"
EVIDENCE = REPO / "docs" / "r14" / "evidence" / "z35-coverage-acc"
Z33_EXPECTATION = (REPO / "docs" / "r14" / "evidence" / "z33-coverage-prod" /
                   "lineage-expectation.json")
Z31_RECORD = (REPO / "docs" / "r14" / "evidence" / "z31-coverage" /
              "coverage.json")

BASE_CANDIDATE = ("6071c3ee54837bc4c3b43c78d696280b20041b594b788"
                  "4215dd66841a7b6bec1")


def _artifacts_present():
    """Can the REAL production entrypoint be driven in this checkout?"""
    if not z35.Z25_MANIFEST.is_file():
        return False
    manifest = json.loads(z35.Z25_MANIFEST.read_text(encoding="utf-8"))
    for group in ("documents", "files"):
        for value in (manifest.get(group) or {}).values():
            path = pathlib.Path(value)
            if not path.is_absolute():
                path = z35.Z25_MANIFEST.parent / path
            if not path.is_file():
                return False
    return True


LIVE = pytest.mark.skipif(
    not _artifacts_present(),
    reason=("the z25 manifest names artifacts under gitignored builds/ that "
            "are absent here; the measurement is carried by this lane's "
            "committed evidence instead, and a skip is a MISSING "
            "measurement, never a pass"))


def _reasons(certificate):
    return [row.get("reason") for row in (certificate or {}).get("reasons")
            or []]


@pytest.fixture(autouse=True)
def _never_leave_a_bind_installed():
    """A guard left bound on a module poisons every later test."""
    yield
    z35.release()
    gate.release()


@pytest.fixture(scope="session")
def corrected_expectation():
    """z33's expectation with its FACE half established from bound history."""
    document, report = z35.build_face_expectation()
    if document is None:
        pytest.skip(f"the historical probe is not bound here: {report}")
    return document, report


@pytest.fixture(scope="session")
def production_runs():
    """The REAL entrypoint, driven three ways, once.

    Session-scoped because each drive re-reads a 9.1 MB probe and
    re-evaluates both hands; three runs is about 90 seconds and this is
    the evidence the whole lane rests on.
    """
    binding = z35.bind_historical_probe()
    probe_sides = (binding.get("document") or {}).get("sides") or {}

    baseline = z25.make_evidence_from_manifest(z35.Z25_MANIFEST)

    downgrade_resolver = z35.resolver_from_manifest(
        expectations={}, probe_sides=probe_sides)
    z35.install(downgrade_resolver, fail_closed=False)
    try:
        downgraded = z25.make_evidence_from_manifest(z35.Z25_MANIFEST)
    finally:
        z35.release()

    closed_resolver = z35.resolver_from_manifest(
        expectations={}, probe_sides=probe_sides)
    refusal = z35.certified_make_evidence(resolver=closed_resolver,
                                          fail_closed=True)
    return {
        "baseline": baseline,
        "downgraded": downgraded,
        "downgrade_resolver": downgrade_resolver,
        "refusal": refusal,
        "closed_resolver": closed_resolver,
    }


# =====================================================================
# PART 1 -- the withdrawn claim, corrected by measurement
# =====================================================================

@LIVE
def test_the_historical_face_census_exists_and_is_hash_bound():
    """z33's hard block is WRONG, and this is how it is known to be.

    z33 reported: "face coverage cannot be established from any
    committed document." The bytes are indeed not committed --
    `builds/_lead/z25/posed-hand.json` is under a gitignored path -- but
    its IDENTITY is: `coarse_probe_sha256` in the COMMITTED
    continuity-certificate declares this exact digest. "Not committed as
    bytes" is not "cannot be established".
    """
    binding = z35.bind_historical_probe()

    assert binding["bound"] is True, binding["reasons"]
    assert binding["bytes"] == 9111154
    assert (binding["measured_sha256"] ==
            binding["committed_binding"]["declared_sha256"])
    assert (binding["committed_binding"]["document"] ==
            "docs/r14/evidence/z25-evaluated-refinement/"
            "continuity-certificate.json")

    census = z35.per_side_face_census(binding["document"])
    assert census["Left"]["face_count_measured"] == 1729
    assert census["Right"]["face_count_measured"] == 1742
    for side in ("Left", "Right"):
        # The count the document DECLARES and the array it CARRIES agree.
        # A face_count with no faces would be exactly the "record read as
        # present-tense truth" this family exists for.
        assert census[side]["face_count_agrees"] is True
        assert census[side]["faces_out_of_range"] == 0
        assert (census[side]["faces_index_into"] ==
                "the per-side vertex_ids order")


@LIVE
def test_a_tampered_artifact_is_refused_before_it_is_read(tmp_path):
    """The hash is checked FIRST, and a mismatch returns no content.

    Reading the file and validating afterwards is how a gitignored
    artifact becomes trusted evidence. This asserts the opposite order:
    a one-byte change and the binding refuses with the artifact's own
    digest quoted, and `document` is never populated.
    """
    genuine = z35.HISTORICAL_PROBE.read_bytes()
    tampered = tmp_path / "posed-hand.json"
    tampered.write_bytes(genuine.replace(b'"face_count"', b'"face_counT"', 1))

    binding = z35.bind_historical_probe(probe_path=tampered)

    assert binding["bound"] is False
    assert z35.NOT_HASH_BOUND_ARTIFACT in _reasons(binding)
    assert "document" not in binding


def test_an_absent_artifact_refuses_rather_than_reporting_clean(tmp_path):
    """Absent evidence is a refusal, never a pass."""
    binding = z35.bind_historical_probe(probe_path=tmp_path / "nothing.json")
    assert binding["bound"] is False
    assert z35.NOT_HASH_BOUND_ARTIFACT in _reasons(binding)

    unbound = z35.bind_historical_probe(
        certificate_path=tmp_path / "no-certificate.json")
    assert unbound["bound"] is False
    assert z35.NO_COMMITTED_BINDING in _reasons(unbound)


# =====================================================================
# PART 2 -- the corrected expectation
# =====================================================================

@LIVE
def test_the_face_expectation_stays_inside_its_own_vertex_scope(
        corrected_expectation):
    """20 faces per side, and not one corner outside the declared domain.

    Scope consistency is load-bearing, not tidiness: `z31._coverage_of`
    raises "reference carries a face naming vertices outside vertex_ids",
    so an expectation that reached past its own 30-vertex domain would be
    UNUSABLE_REFERENCE -- a refusal that looks like strictness and is
    actually a broken document.
    """
    document, report = corrected_expectation

    assert report["established"] is True
    assert report["reasons"] == []
    for side in ("Left", "Right"):
        establishes = document["establishes"][side]
        domain = set(establishes["vertex_ids"])
        assert len(domain) == 30
        assert report["sides"][side]["faces_established"] == 20
        assert len(establishes["faces"]) == 20
        for face in establishes["faces"]:
            assert set(face) <= domain
        # The vertex half is z33's, untouched: this lane added faces and
        # moved no scored vertex.
        base = json.loads(Z33_EXPECTATION.read_text(encoding="utf-8"))
        assert establishes["vertex_ids"] == base["establishes"][side][
            "vertex_ids"]
        assert "faces_unestablished_because" not in establishes


@LIVE
def test_the_corrected_expectation_is_still_hash_bound(corrected_expectation):
    """Adding faces re-digests; widening `establishes` afterwards refuses.

    The digest is what makes the document an EXPECTATION rather than a
    suggestion. An editor who widens it to match a candidate that shrank
    breaks the digest, and the gate refuses.
    """
    document, _ = corrected_expectation
    assert gate.expectation_digest(document) == document["expectation_sha256"]

    widened = copy.deepcopy(document)
    widened["establishes"]["Left"]["vertex_ids"] = widened["establishes"][
        "Left"]["vertex_ids"][:10]
    read = gate.read_expectation(widened, "Left")
    assert gate.NOT_HASH_BOUND in [row["reason"] for row in read["reasons"]]
    assert read["established"] is False


@LIVE
def test_the_corrected_expectation_now_itemises_the_lost_faces(
        corrected_expectation):
    """z33's open item 2, closed by replay -- no re-probe, no Blender.

    z33 could only report the face block as UNESTABLISHED, so 20 faces
    per side left the subject anonymously, exactly as the 20 vertices
    once did. With the face half established the same recorded loss
    names them.
    """
    document, _ = corrected_expectation
    replay = z35.replay_recorded_loss(document)

    for side in ("Left", "Right"):
        row = replay["sides"][side]
        assert row["status"] == gate.REFUSED
        # The refusal that USED to fire is gone; the real defect remains.
        assert gate.UNESTABLISHED_FACES not in row["reasons"]
        assert z31.VERTICES_LEFT in row["reasons"]
        assert z31.FACES_LEFT_BY_VERTEX in row["reasons"]
        assert row["vertices"]["dropped"] == 20
        assert row["vertices"]["retained"] == 10
        assert row["faces"]["expected"] == 20
        assert row["faces"]["lost_by_vertex_absence"] == 20
        assert len(row["faces"]["keys_lost"]) == 20

    # ...and the same loss against z33's shipped document still reports
    # the face half as unestablished. Both statements are about the same
    # recorded loss; only the expectation changed.
    z33_document = json.loads(Z33_EXPECTATION.read_text(encoding="utf-8"))
    z33_replay = z35.replay_recorded_loss(z33_document)
    for side in ("Left", "Right"):
        row = z33_replay["sides"][side]
        assert gate.UNESTABLISHED_FACES in row["reasons"]
        assert row["faces"]["UNESTABLISHED"] is True
        assert "lost_by_vertex_absence" not in row["faces"]


@LIVE
def test_the_base_probe_may_not_certify_the_base_subject(
        corrected_expectation):
    """The tempting shortcut, refused by the gate rather than by prose.

    The corrected expectation is exogenous to the z29 candidate BECAUSE
    it descends from the base. Point it at the BASE subject -- the z25
    evaluated subject, whose candidate_sha256 IS the base -- and it
    becomes the candidate judging itself. That must be refused
    automatically, or the correction in part 1 quietly licenses
    candidate-against-itself certification.
    """
    document, _ = corrected_expectation
    assert (document["established_by"]["candidate_sha256"] == BASE_CANDIDATE)

    subject = {
        "side": "Left",
        "candidate_sha256": BASE_CANDIDATE,
        "evidence_digest": "d" * 64,
        "producer": "factory.motion.pinchfeasibility.merge_evaluated_subjects",
        "vertex_ids": list(document["establishes"]["Left"]["vertex_ids"]),
        "faces": [list(face) for face in
                  document["establishes"]["Left"]["faces"]],
        "vertex_region": {vertex: "thumb_body" for vertex in
                          document["establishes"]["Left"]["vertex_ids"]},
    }
    certificate = gate.certify_subject(subject, document)

    assert certificate["status"] == gate.REFUSED
    assert gate.SELF_REFERENCE in _reasons(certificate)


# =====================================================================
# PART 3 -- the production entrypoint. THE HEADLINE.
# =====================================================================

@LIVE
def test_z33s_own_wiring_does_not_move_the_production_verdict(
        production_runs):
    """DELIVERED IS NOT PROTECTED -- measured, at the real entrypoint.

    z33's proposed hunk 4 installs `guard_result` at the real candidate
    path, which downgrades `status` and adds `coverage_certificate`,
    `coverage_status` and stop reasons. `make_evidence` reads none of
    them: it recomputes the side verdict from `evaluated["pinch"]
    ["status"]`, the compacted collision status and the five signed
    condition verdicts, and copies `side_records` field by field.

    So the guard fires on both sides, refuses both, and the document a
    human reads is unchanged. That is the whole reason this lane exists,
    and it is asserted from a real run rather than argued.
    """
    baseline = production_runs["baseline"]
    downgraded = production_runs["downgraded"]
    resolver = production_runs["downgrade_resolver"]

    # The guard really did fire, on both sides, and really did refuse.
    assert [row["side"] for row in resolver.gated] == ["Left", "Right"]
    for row in resolver.gated:
        assert row["coverage_status"] == gate.REFUSED
        assert gate.NO_LINEAGE in row["reasons"]
        assert gate.ABSENT_CENSUS in row["reasons"]

    # And the verdict did not move one character.
    report = z35.propagation_report(baseline, downgraded)
    assert report["propagated"] is False
    assert z35.NOT_PROPAGATED in [row["reason"] for row in report["reasons"]]
    assert baseline["status"] == downgraded["status"] == "DELIVERED_ROUTE_C"
    for side in ("Left", "Right"):
        assert (baseline["sides"][side]["status"] ==
                downgraded["sides"][side]["status"])
        assert [key for key in downgraded["sides"][side]
                if "coverage" in key] == []


@LIVE
def test_the_real_entrypoint_refuses_when_the_gate_is_fail_closed(
        production_runs):
    """The production entrypoint, unmodified, now refuses. End of chain.

    A raise is not stylistic here: it is the only mechanism measured to
    survive `make_evidence`, which discards every field the guard
    writes. The refusal carries the whole certificate, so it says WHY
    rather than only THAT -- refusing without measuring is how 20
    vertices per hand stayed anonymous.
    """
    refusal = production_runs["refusal"]

    assert refusal["status"] == "REFUSED"
    assert refusal["entrypoint"] == z35.ACCEPTANCE_ENTRYPOINT
    assert refusal["refused_at"] == z35.SIDE_ENTRYPOINT
    reasons = _reasons(refusal["certificate"])
    assert gate.NO_LINEAGE in reasons
    assert gate.ABSENT_CENSUS in reasons
    # It refused BEFORE producing a verdict, so no DELIVERED_ROUTE_C
    # exists for anybody to read.
    assert "sides" not in refusal
    # And the guarded side result it carries is already downgraded, so a
    # caller that catches the exception and reads the result still
    # cannot find a PASS.
    assert refusal["guarded_side_result"]["status"] == pinch.STOP
    assert refusal["guarded_side_result"]["coverage_status"] == gate.REFUSED


@LIVE
def test_the_evidence_cli_cannot_publish_a_verdict_over_a_refusal(tmp_path):
    """The outermost production entrypoint: `z25 evidence --manifest ...`.

    `_evidence` returns 0 for PASS, PARTIAL and DELIVERED_ROUTE_C, then
    writes the document with `write_new`. Under the installed gate the
    refusal reaches the CLI as an exception, so no document is written
    and no exit code says otherwise. An unmeasured exit is not a zero.
    """
    binding = z35.bind_historical_probe()
    resolver = z35.resolver_from_manifest(
        expectations={},
        probe_sides=(binding.get("document") or {}).get("sides") or {})
    out = tmp_path / "evaluated-feasibility.json"

    z35.install(resolver, fail_closed=True)
    try:
        with pytest.raises(z35.AcceptanceRefused) as raised:
            z25.main(["evidence", "--manifest", str(z35.Z25_MANIFEST),
                      "--out", str(out)])
    finally:
        z35.release()

    assert gate.NO_LINEAGE in _reasons(raised.value.certificate)
    assert not out.exists(), (
        "the CLI wrote an evidence document over a coverage refusal")


@LIVE
def test_a_fail_closed_stopped_result_crashes_instead_of_refusing():
    """z33's hunk 3, flipped fail-closed, is fail-CRASH at this caller.

    z33 proposed `COVERAGE_GATE` with an early `_stopped_result` return
    and flagged that the `None` default is permissive. Measured here:
    flipping it does not produce a refusal, it produces
    `KeyError: 'conditions'` inside `make_evidence`, because
    `_stopped_result` carries no `opposition["conditions"]` block and
    the acceptance path deep-copies five signed conditions out of it.

    The process does stop, so nothing is certified -- but the message a
    reader gets names no coverage, no side and no vertex. That is a
    material fact for the Lead's flip, and it is why this lane raises a
    typed refusal instead.
    """
    original = pinch.evaluate_side

    def stopped_early(subject):
        if subject.get("candidate_sha256") != BASE_CANDIDATE:
            return original(subject)
        return pinch._stopped_result(subject, ["COVERAGE NO_LINEAGE"])

    pinch.evaluate_side = stopped_early
    try:
        with pytest.raises(KeyError) as raised:
            z25.make_evidence_from_manifest(z35.Z25_MANIFEST)
    finally:
        pinch.evaluate_side = original

    assert raised.value.args[0] == "conditions"
    assert "COVERAGE" not in str(raised.value)


# =====================================================================
# PART 4 -- the discriminator z33 shipped does not discriminate
# =====================================================================

def test_is_synthetic_control_does_not_match_the_production_controls():
    """z33's exemption predicate matches none of the real control subjects.

    z33's wiring hazard is real -- a blanket bind turns the positive
    control from PASS to STOP and `_control_results` raises ValueError,
    reproduced here from the committed fixture. Its proposed
    discriminator, `is_synthetic_control`, tests for
    `producer == pinchfeasibility.synthetic_control` and a zero
    candidate hash. The production controls are built from
    `tests/fixtures/motion/zyvrax-thumb-pinch-feasibility-1.json` and
    carry neither, so a caller that exempted on that predicate would
    still break the controls.
    """
    fixture = json.loads(
        (REPO / "tests" / "fixtures" / "motion" /
         "zyvrax-thumb-pinch-feasibility-1.json").read_text(encoding="utf-8"))
    digest = "f" * 64
    matched = []
    first = None
    for case in ("positive", "planar"):
        for side in ("Left", "Right"):
            subject, _expected = z25._fixture_control_subject(
                fixture, digest, case, side)
            first = first or subject
            matched.append(gate.is_synthetic_control(subject))
            assert subject["producer"].endswith(
                "zyvrax-thumb-pinch-feasibility-1.json")

    assert len(matched) == 4, "the committed control fixture lost a case"
    assert not any(matched), (
        "is_synthetic_control matched a production control; the measured "
        "state is that it matches none of them")

    # The manifest-derived discriminator does the job the predicate was
    # meant to do, and cannot exempt the real candidate: the candidate is
    # identified by the hash of the .blend the manifest names.
    resolver = z35.ManifestResolver(BASE_CANDIDATE, {})
    assert resolver.is_the_candidate({"candidate_sha256": BASE_CANDIDATE})
    assert not resolver.is_the_candidate(first)


# =====================================================================
# PART 5 -- the document-level guard, and what it may never do
# =====================================================================

def test_the_document_guard_only_ever_moves_a_verdict_down():
    """`guard_evidence_document` adds refusals; it cannot manufacture a pass.

    A guard that could raise a status would be a re-baseline wearing a
    safety name. The certified case must come through untouched, and the
    refused case must move DOWN and never up.
    """
    document = {
        "status": "DELIVERED_ROUTE_C",
        "sides": {"Left": {"status": "PASS"}, "Right": {"status": "PASS"}},
    }
    certified = z35.guard_evidence_document(
        document,
        [{"side": side, "coverage_status": gate.CERTIFIED, "reasons": []}
         for side in ("Left", "Right")])
    assert certified["status"] == "DELIVERED_ROUTE_C"
    assert certified["sides"]["Left"]["status"] == "PASS"
    assert certified["coverage"]["sides_refused"] == []

    refused = z35.guard_evidence_document(
        document,
        [{"side": "Left", "coverage_status": gate.REFUSED,
          "reasons": [gate.NO_LINEAGE]},
         {"side": "Right", "coverage_status": gate.CERTIFIED,
          "reasons": []}])
    assert refused["status"] == "REFUSED"
    assert refused["sides"]["Left"]["status"] == pinch.STOP
    assert refused["sides"]["Right"]["status"] == "PASS"
    assert refused["coverage"]["sides_refused"] == ["Left"]

    # A FAIL is worse than a refusal and stays FAIL.
    failed = z35.guard_evidence_document(
        {"status": "FAIL", "sides": {"Left": {"status": "FAIL"}}},
        [{"side": "Left", "coverage_status": gate.REFUSED, "reasons": []}])
    assert failed["status"] == "FAIL"


def test_a_swallowed_refusal_is_detectable_in_the_record():
    """A caller may catch the refusal; it may not then publish DELIVERED.

    Negative fixture 6 of z33, at the verdict rather than the side: an
    `except` around `make_evidence` swallows `AcceptanceRefused`, and
    whatever the caller then reports is checkable against the refusal
    that actually happened.
    """
    refusal = {"schema": z35.SCHEMA, "status": "REFUSED"}

    lie = z35.verdict_is_honest(refusal, "DELIVERED_ROUTE_C")
    assert lie["honest"] is False
    assert lie["reason"] == gate.SWALLOWED

    assert z35.verdict_is_honest(refusal, "REFUSED")["honest"] is True
    assert z35.verdict_is_honest(refusal, "FAIL")["honest"] is True


def test_propagation_report_calls_an_unmoved_verdict_unpropagated():
    """The instrument that produced the headline, tested on both answers.

    A measurement that can only return one answer is not a measurement.
    """
    before = {"status": "DELIVERED_ROUTE_C",
              "sides": {"Left": {"status": "STOP"}}}
    unmoved = z35.propagation_report(before, copy.deepcopy(before))
    assert unmoved["propagated"] is False

    moved = z35.propagation_report(
        before, {"status": "REFUSED", "sides": {"Left": {"status": "STOP"}}})
    assert moved["propagated"] is True

    key_only = z35.propagation_report(
        before, {"status": "DELIVERED_ROUTE_C",
                 "sides": {"Left": {"status": "STOP",
                                    "coverage_status": gate.REFUSED}}})
    assert key_only["propagated"] is True
    assert key_only["coverage_keys_reaching_the_document"] == [
        "coverage_status"]


# =====================================================================
# PART 6 -- the bind, and what the fail-closed flip would stop
# =====================================================================

def test_install_refuses_to_stack_on_top_of_z33s_bind():
    """Two guards on one seam make the refusal's origin unreadable."""
    gate.enforce(lambda _subject: None)
    try:
        with pytest.raises(RuntimeError, match="already bound|enforce"):
            z35.install(z35.ManifestResolver(BASE_CANDIDATE, {}))
    finally:
        gate.release()
    assert z35.is_installed() is False


def test_release_restores_the_unguarded_entrypoint():
    """A bind that outlives its caller silently gates unrelated work."""
    original = pinch.evaluate_side
    z35.install(z35.ManifestResolver(BASE_CANDIDATE, {}))
    assert z35.is_installed() is True
    assert pinch.evaluate_side is not original
    z35.release()
    assert pinch.evaluate_side is original
    assert z35.is_installed() is False


def test_an_unrecognised_subject_is_exempt_and_the_exemption_is_RECORDED():
    """The gate exempts nothing; the caller declares it, visibly, in data.

    A hole inside the gate is invisible. A hole on the resolver is a
    list somebody can read, and it is written into this lane's evidence.
    """
    resolver = z35.ManifestResolver(BASE_CANDIDATE, {})
    control = pinch.synthetic_control("positive", "Left")

    z35.install(resolver, fail_closed=True)
    try:
        result = pinch.evaluate_side(control)
    finally:
        z35.release()

    assert result["status"] == "PASS"
    assert len(resolver.declared_exemptions) == 1
    assert resolver.declared_exemptions[0]["why"].startswith(
        "not the manifest's candidate")
    assert resolver.gated == []


def test_census_evidence_is_required_even_with_no_probe_side_supplied():
    """A missing census must refuse, not be skipped for want of a document.

    FOUND BY ATTACKING THIS SUITE, not by reading it. The mutation
    `require_census -> False` escaped every other test here, because the
    resolver in those tests supplies probe sides and `certify_subject`
    runs the census whenever a probe side is present at all. So the flag
    itself was untested, and a caller whose resolver knows no probe side
    would have skipped census validation silently -- absent evidence
    read as no evidence needed.
    """
    resolver = z35.ManifestResolver(BASE_CANDIDATE, {})   # no probe sides
    subject = {"side": "Left", "candidate_sha256": BASE_CANDIDATE}

    z35.install(resolver, fail_closed=True, require_census=True)
    try:
        with pytest.raises(z35.AcceptanceRefused) as raised:
            pinch.evaluate_side(subject)
    finally:
        z35.release()
    assert gate.ABSENT_CENSUS in _reasons(raised.value.certificate)

    lax = z35.ManifestResolver(BASE_CANDIDATE, {})
    z35.install(lax, fail_closed=False, require_census=False)
    try:
        result = pinch.evaluate_side(subject)
    finally:
        z35.release()
    # Still refused -- for want of a lineage, not for want of a census.
    assert result["coverage_status"] == gate.REFUSED
    assert gate.ABSENT_CENSUS not in _reasons(
        result["coverage_certificate"]), (
        "require_census=False must actually skip the census; if it does "
        "not, the flag is decorative and the test above proves nothing")


def test_the_caller_census_is_an_ast_walk_and_names_a_floor():
    """Never a substring scan, and never reported as a complete list.

    `blend_writer_census` is the standing lesson that a substring scan
    counts docstrings as call sites -- and this file's own docstring
    names `evaluate_side` seven times. The retained lesson
    `a-scan-for-a-literal-call-misses-delegation` is why the result
    declares its blind spot rather than claiming completeness.
    """
    census = z35.evaluate_side_callers()
    sites = {(row["file"], row["call"]) for row in census["call_sites"]}

    assert ("tools/af/z25_evaluated_feasibility.py", "evaluate_side") in sites
    assert ("factory/motion/pinchfeasibility.py", "evaluate_side") in sites
    assert all(not row["file"].startswith("tests/")
               for row in census["call_sites"])
    assert "delegation" in census["known_blind_spot"]

    lines = sorted(row["line"] for row in census["call_sites"]
                   if row["file"] == "tools/af/z25_evaluated_feasibility.py")
    assert len(lines) == 2, (
        "the two production call sites are not equivalent: one scores the "
        "declared controls and one scores the real candidate")


# =====================================================================
# PART 7 -- this lane did not tune the instrument
# =====================================================================

def test_this_lane_changed_no_threshold():
    """Asserted from the module's AST, so quoting a floor is not enough.

    A module that merely mentioned `WEIGHT_FLOOR` in prose passes; one
    that assigns it fails. The scored subject's scope, the 0.5
    dominant-influence floor, the 0.35 cut, `ring_k`, the 5 mm
    requirement and O4 are all untouched by this lane, and this is the
    check that says so mechanically.
    """
    tree = ast.parse(MODULE_SOURCE.read_text(encoding="utf-8"))
    forbidden = {"WEIGHT_FLOOR", "COLLAR_RING_K", "PINCH_CEILING_MM",
                 "DISTAL_FRACTION", "INTERSECTION_EPS_MM", "RING_K"}
    assigned = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned.add(target.id)
                if isinstance(target, ast.Attribute):
                    assigned.add(target.attr)
    assert not (assigned & forbidden)

    numbers = [node.value for node in ast.walk(tree)
               if isinstance(node, ast.Constant)
               and isinstance(node.value, float)]
    assert numbers == [], f"a float literal appeared in the gate: {numbers}"


def test_the_module_never_writes_a_forbidden_path():
    """This lane owns four paths and edits no shared producer.

    `pinchfeasibility.py`, `posed_hand_probe.py`, `z31_coverage.py` and
    `z33_coverage_gate.py` are read and CALLED here, never written. The
    binds this module installs are process-local and released.
    """
    source = MODULE_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    written = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("write_bytes", "write_text", "open"):
                written.add(node.func.attr)
    assert written <= {"write_bytes"}, (
        "the producer must write bytes; write_text emits CRLF on Windows "
        "and would rewrite a hash-bound document")

    # Everything the producer writes lands in this lane's owned evidence
    # directory. The shared producers are imported and CALLED, never
    # opened for writing.
    assert z35.EVIDENCE_DIR.relative_to(REPO).as_posix() == (
        "docs/r14/evidence/z35-coverage-acc")
    assert "z33_coverage_gate" in source and "z31_coverage" in source


# =====================================================================
# PART 8 -- the committed record of what was measured
# =====================================================================

def test_the_committed_evidence_records_the_measurement():
    """Where the live artifacts are absent, THIS is the measurement.

    A skipped production drive proves nothing, so the numbers it
    produced are committed and asserted here. This test runs everywhere
    and is the reason a bare checkout still carries the finding.
    """
    propagation = json.loads(
        (EVIDENCE / "acceptance-propagation.json").read_text(
            encoding="utf-8"))

    assert propagation["entrypoint"] == z35.ACCEPTANCE_ENTRYPOINT
    assert propagation["ungated"]["status"] == "DELIVERED_ROUTE_C"
    assert propagation["z33_hunk_4_verbatim"]["status"] == "DELIVERED_ROUTE_C"
    assert propagation["z33_hunk_4_verbatim"]["verdict_moved"] is False
    assert (propagation["z33_hunk_4_verbatim"]["propagation"]
            ["coverage_keys_reaching_the_document"] == [])
    assert propagation["z35_fail_closed"]["status"] == "REFUSED"
    assert gate.NO_LINEAGE in propagation["z35_fail_closed"]["reasons"]
    assert gate.ABSENT_CENSUS in propagation["z35_fail_closed"]["reasons"]

    coverage = json.loads(
        (EVIDENCE / "historical-face-coverage.json").read_text(
            encoding="utf-8"))
    assert coverage["established"] is True
    assert coverage["census"]["Left"]["face_count_measured"] == 1729
    assert coverage["census"]["Right"]["face_count_measured"] == 1742
    assert coverage["binding"]["bound"] is True

    replay = json.loads(
        (EVIDENCE / "recorded-loss-replay.json").read_text(encoding="utf-8"))
    for side in ("Left", "Right"):
        assert replay["sides"][side]["faces"]["lost_by_vertex_absence"] == 20


def test_the_committed_expectation_verifies_its_own_digest():
    """A document that cannot verify itself is a suggestion."""
    document = json.loads(
        (EVIDENCE / "lineage-expectation-faces.json").read_text(
            encoding="utf-8"))
    assert document["schema"] == gate.LINEAGE_SCHEMA
    assert gate.expectation_digest(document) == document["expectation_sha256"]

    read = gate.read_expectation(document, "Left")
    assert read["established"] is True
    assert len(read["faces"]) == 20
    assert len(read["vertex_ids"]) == 30


def test_the_committed_expectation_is_still_exogenous_to_its_subject():
    """The correction may not become a licence to certify a thing by itself."""
    document = json.loads(
        (EVIDENCE / "lineage-expectation-faces.json").read_text(
            encoding="utf-8"))
    subject_under_test = document["subject_under_test"]["candidate_sha256"]

    assert document["established_by"]["candidate_sha256"] != subject_under_test
    assert document["face_source"]["sha256"] != subject_under_test
    assert document["face_source"]["content_is_committed"] is False
    assert document["face_source"]["identity_is_committed"] is True
    assert str(document["derived_from"]) not in gate.CIRCULAR_SOURCES
