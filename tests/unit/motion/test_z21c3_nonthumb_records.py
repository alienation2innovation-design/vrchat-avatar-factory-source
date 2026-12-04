"""The C3 defect record says what it measured, and keeps what it cannot settle.

These tests read the DURABLE COMMITTED record under `docs/`, not the copy in
`builds/`, because `builds/` is gitignored and a test that depends on it passes
only on the machine that produced it.

Every cross-check here is RECOMPUTED from z21's independent evidence rather
than read out of the record's own summary fields. A record that grades its own
homework is not evidence, and `pair_sets_identical: true` sitting inside the
file it describes is exactly that.
"""
from __future__ import annotations

import json
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[3]
RECORD = REPO / "docs/r14/evidence/z21c3-nonthumb/defect-records.json"
FROZEN = REPO / "docs/r14/evidence/z21-thumb-cause/g-frozen-controls.json"
PERFRAME = REPO / "docs/r14/evidence/z21-thumb-cause/c3-perframe-accounting.json"
MIRROR = REPO / "builds/_agents/z21c3-nonthumb-ownership/defect-records.json"

#: The four pairs and nine vertices z21 published, written out rather than
#: derived, so a producer change that silently moves the set is caught.
PUBLISHED_VERTICES = [19659, 19706, 19707, 19718, 19719, 19720,
                      20208, 20209, 21838]


@pytest.fixture(scope="module")
def record():
    assert RECORD.exists(), (
        "the durable committed record is missing; a record that lives only in "
        "builds/ dies at commit")
    return json.loads(RECORD.read_bytes())


@pytest.fixture(scope="module")
def left(record):
    return record["sides"]["Left"]


def test_the_record_describes_bytes_it_can_name(record):
    """A record that cannot say which bytes it describes is not evidence."""
    identity = record["identity"]
    assert identity["candidate_sha256"]
    assert identity["collar_allowance_canonical_sha256"]
    assert identity["frozen_controls_sha256"]
    for path, digest in identity["input_file_sha256"].items():
        assert len(digest) == 64, path
    assert identity["input_file_sha256"], "no input was hashed"


def test_the_weight_field_is_the_frozen_control(left):
    """The instrument is the frozen one, checked against the frozen file."""
    frozen = json.loads(FROZEN.read_bytes())["Left"]
    assert left["weight_digest"] == frozen["weight_digest"]
    assert left["occurrences_total"] == frozen["measured"]["non_thumb"] == 57
    assert left["thumb_involved_occurrences"] == frozen["measured"][
        "thumb_involved"] == 0
    assert left["min_pad_gap_mm"] == frozen["measured"]["min_pad_gap_mm"]


def test_both_numbers_are_kept_never_one(left):
    """57 occurrences over 4 distinct pairs.

    z21's Right residual was 8 occurrences over 2 distinct pairs; reporting
    either number alone hides the shape, so both must survive.
    """
    assert left["occurrences_total"] == 57
    assert left["distinct_pairs"] == 4
    assert sum(row["occurrences"] for row in left["rows"]) == 57


def test_every_row_carries_what_C3_demands(left):
    """count, digits, vertices, and the frames it appears in."""
    for row in left["rows"]:
        assert row["occurrences"] > 0
        assert row["digits"] == ["index"]
        assert len(row["vertices"]) == 6
        assert len(row["frames"]) == row["occurrences"]
        assert len(set(row["frames"])) == row["occurrences"], (
            "a repeated frame means the (pair, frame) identity collapsed")
        assert row["frames"] == sorted(row["frames"])
        assert row["frame_span"] == [min(row["frames"]), max(row["frames"])]
        assert len(row["vertex_evidence"]) == len(row["vertices"])


def test_the_non_thumb_statement_is_measured_on_three_legs(left):
    """Not a remembered claim: labels, pad membership, and weight mass."""
    for row in left["rows"]:
        for evidence in row["vertex_evidence"]:
            assert evidence["region_label_is_known"], evidence["vertex"]
            assert evidence["region_digit"] != "thumb", evidence["vertex"]
            assert evidence["in_thumb_pad"] is False, evidence["vertex"]
            assert evidence["thumb_bone_mass"] == 0.0, evidence["vertex"]
            assert not any(
                "Thumb" in bone for bone in evidence["influences"]), (
                    "a thumb bone appears in the influence row of vertex "
                    "{0} while its mass reads zero".format(evidence["vertex"]))


def test_zero_thumb_mass_is_exact_not_a_tolerance(left):
    """Leg 3 compares against zero. A tolerance here would be tuning the
    instrument to obtain the answer the lane wanted."""
    rule = json.loads(RECORD.read_bytes())["classification_rule"]
    assert "exact zero" in rule["no_tolerance_was_introduced"]
    masses = {evidence["thumb_bone_mass"]
              for row in left["rows"] for evidence in row["vertex_evidence"]}
    assert masses == {0.0}


def test_the_nine_vertices_are_the_published_set(left):
    assert left["vertices_involved"] == PUBLISHED_VERTICES


def test_the_fold_is_index_base_flesh_proximal_of_its_own_root(left):
    """Every labelled vertex sits at NEGATIVE digit fraction.

    That is the C2 negative-fraction mechanism, not a thumb property, and it
    is why this defect is not z21's. Palm-labelled vertices carry no fraction
    at all, which is a fact about the probe and is recorded as one.
    """
    fractions = [e["digit_fraction"] for row in left["rows"]
                 for e in row["vertex_evidence"]
                 if e["region_digit"] == "index"]
    assert fractions, "no index-labelled vertex in the record"
    assert all(f < 0.0 for f in fractions), fractions
    palm = [e["digit_fraction"] for row in left["rows"]
            for e in row["vertex_evidence"] if e["region_digit"] == "palm"]
    assert all(f is None for f in palm)


def test_nothing_this_lane_could_edit_is_in_the_rows(left):
    """The 57 sit entirely outside the smoothing lane's editable set, which is
    why they are invariant across profiles rather than merely unlucky."""
    assert left["any_row_vertex_was_editable"] == []
    assert left["editable_vertices_count"] > 0


def test_the_cross_check_is_recomputed_not_believed(left):
    """Recompute the pair-and-frame comparison against z21's own record.

    The record carries `pair_sets_identical`; believing that field would test
    the producer's opinion of itself.
    """
    published = json.loads(PERFRAME.read_bytes())
    block = published["sides"]["Left"]["thumb@0.8 middle@0.75 (optimum)"]
    theirs = {
        tuple(tuple(int(v) for v in tri) for tri in entry["pair_key"]):
            sorted(float(f) for f in entry["frames"])
        for entry in block["classes"]["not_thumb_caused"]}
    mine = {tuple(tuple(v) for v in row["triangle_pair"]): sorted(row["frames"])
            for row in left["rows"]}
    assert sorted(theirs) == sorted(mine)
    for key, frames in mine.items():
        assert theirs[key] == frames, key
    assert sum(len(v) for v in theirs.values()) == 57


def test_the_57_are_invariant_across_two_different_weight_fields(left):
    """z21 measured them under a cap_out profile; this lane under the frozen
    ring-transition control. Same pairs and same frames from two different
    weight fields is a measured invariance, and the record must claim it as
    one rather than as a restatement."""
    check = left["cross_check"]
    assert check["applicable"] is True
    assert check["their_profile_is_a_different_weight_field"] is True
    assert check["invariant_across_the_two_profiles"] is True


def test_no_occurrence_was_dropped_or_rounded(left):
    counts = left["verdict_counts"]
    assert sum(counts.values()) == left["distinct_pairs"]
    for row in left["rows"]:
        assert row["non_thumb_verdict"] in (
            "NOT_THUMB_PRESENT", "THUMB_PRESENT", "AMBIGUOUS")
        if row["non_thumb_verdict"] == "AMBIGUOUS":
            assert row["ambiguity_reasons"], row["row_id"]
            assert row["what_would_settle_it"], row["row_id"]
    assert left["ambiguous_rows"] == [
        row["row_id"] for row in left["rows"]
        if row["non_thumb_verdict"] == "AMBIGUOUS"]


def test_an_ambiguous_row_would_keep_its_place(left):
    """The negative fixture. Today nothing is ambiguous; the point is that a
    row which became ambiguous would still be counted, not dropped."""
    rows = list(left["rows"])
    rows.append({"row_id": "NT-L9", "occurrences": 3,
                 "non_thumb_verdict": "AMBIGUOUS",
                 "ambiguity_reasons": ["synthetic"],
                 "what_would_settle_it": ["synthetic"]})
    ambiguous = [r for r in rows if r["non_thumb_verdict"] == "AMBIGUOUS"]
    assert len(ambiguous) == 1
    assert sum(r["occurrences"] for r in rows) == 60, (
        "an ambiguous row must still contribute its occurrences to the total")


def test_the_right_has_no_non_thumb_class_but_still_has_a_residual(record):
    """`non_thumb: 0` must never be readable as `no residual`."""
    right = record["sides"]["Right"]
    assert right["occurrences_total"] == 0
    assert right["rows"] == []
    context = right["thumb_involved_context"]
    assert context["occurrences"] == 8
    assert context["distinct_pairs"] == 2
    assert len(context["vertices"]) == 7


def test_the_right_residual_is_the_generated_plane(record):
    """Independent corroboration of the web-ring ruling from a different tool
    path: the thumb-side vertices sit at 0.4681, above the 0.35 cut."""
    context = record["sides"]["Right"]["thumb_involved_context"]
    thumb_side = [e for row in context["rows"] for e in row["vertex_evidence"]
                  if e["region"] == "thumb_body"]
    assert thumb_side
    for evidence in thumb_side:
        assert 0.4681 <= evidence["digit_fraction"] < 0.4682
        assert evidence["digit_fraction"] > 0.35, (
            "above the cut, therefore protected from every weight lever")


def test_NT_R1_is_carried_forward_not_deleted(record):
    """It is real, it is profile-dependent, and this lane did not reproduce
    it. Reporting only what the frozen control shows would delete it."""
    carried = record["carried_forward"]
    assert len(carried) == 1
    row = carried[0]
    assert row["row_id"] == "NT-R1"
    assert row["occurrences"] == 8
    assert row["thumb_present"] is False
    assert row["reproduced_by_this_lane"] is False
    assert row["why_not"]
    assert row["what_would_settle_it"]
    assert len(row["source_sha256"]) == 64


def test_the_record_does_not_claim_a_repair(record):
    """Closing C3 is accounting. The 57 are open defects after it, and the
    file must not read as though they are not."""
    for row in record["sides"]["Left"]["rows"]:
        assert row["status"].startswith("OPEN DEFECT")
        assert "not repaired" in row["status"]
        assert "not waived" in row["status"]
    disclaimers = " ".join(record["what_this_does_not_mean"]).lower()
    for phrase in ("not repaired", "not waived", "not exempted",
                   "not called acceptable"):
        assert phrase in disclaimers


def test_ownership_is_proposed_and_not_assigned(record):
    """The Lead assigns the DAG owner. Proposing is not creating.

    This deliberately does NOT assert what the live DAG contains: the live
    graph is not this file's to pin, and a test that froze it would fail the
    moment the Lead did the thing this record asks for.
    """
    ownership = record["ownership"]
    assert ownership["assigned_here"] is False
    assert record["c3_accounting"]["owner_assigned"] is False
    assert ownership["z21_proposed_owner"] == "z26-digit-base-folds"
    assert ownership["proposal_for_the_lead"]["first_phase"].startswith(
        "diagnosis")
    for entry in ownership["existing_nodes_checked_against_live_acceptance"]:
        assert entry["fits"] is False
        assert entry["why"]


def test_the_accounting_half_is_complete_and_says_which_half_is_not(record):
    accounting = record["c3_accounting"]
    assert accounting["every_excluded_occurrence_has_a_row"] is True
    assert accounting["occurrences_accounted"] == 57
    assert accounting["rows_delivered"] == 5
    assert "ownership" in accounting["accounting_complete_ownership_not"].lower()


def test_the_parked_thumb_control_is_not_leaned_on(record):
    """C1's control is contaminated. The classification must rest on
    same-frame evidence and must say why."""
    rule = record["classification_rule"]
    assert "CONTAMINATED" in rule["why_the_parked_thumb_control_is_not_used"]
    assert len(rule["legs"]) == 3
    assert rule["legs_1_and_thumb_present_are_not_independent"]


def test_the_durable_copy_and_the_build_copy_are_byte_identical():
    """`broker finish` hashes the builds copy; the committed copy is what
    survives. They are the same bytes or the record has two versions."""
    if not MIRROR.exists():
        pytest.skip("the builds/ mirror is absent (gitignored, not a defect)")
    assert MIRROR.read_bytes() == RECORD.read_bytes()


def test_the_content_digest_is_recomputable_from_the_record(record):
    """RECOMPUTED, not read. The digest exists so a later reader can re-run
    the producer and compare the MEASUREMENT rather than the bytes -- two
    runs differ in their timestamps and in the live-DAG join by design."""
    from tools.af.z21c3_nonthumb_records import content_digest

    assert content_digest(record) == record["content_digest"]["sha256"]
    excluded = record["content_digest"]["excluded_fields"]
    assert "generated_utc" in excluded
    assert "ownership/live_dag/sha256" in excluded


def test_the_content_digest_notices_a_changed_measurement(record):
    """The negative fixture. A digest that covers nothing would still match."""
    from tools.af.z21c3_nonthumb_records import content_digest

    tampered = json.loads(json.dumps(record))
    tampered["sides"]["Left"]["rows"][0]["occurrences"] = 999
    assert content_digest(tampered) != record["content_digest"]["sha256"]
    tampered = json.loads(json.dumps(record))
    tampered["sides"]["Left"]["rows"][0]["vertex_evidence"][0][
        "thumb_bone_mass"] = 0.5
    assert content_digest(tampered) != record["content_digest"]["sha256"]


def test_the_record_is_LF_and_ends_with_a_newline():
    """`Path.write_text()` emits CRLF on Windows while .gitattributes pins LF,
    and git's stat cache will call such a file clean."""
    blob = RECORD.read_bytes()
    assert b"\r\n" not in blob
    assert blob.endswith(b"\n")
